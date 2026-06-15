#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>

namespace
{
constexpr uint32_t kMaxFrameSizeBytes = 16U * 1024U * 1024U;
constexpr int kHelperPipeFd = 3;

bool ReadExact(int fd, void * buffer, size_t size)
{
  auto * data = static_cast<uint8_t *>(buffer);
  size_t total = 0;

  while (total < size) {
    const ssize_t bytes_read = read(fd, data + total, size - total);
    if (bytes_read == 0) {
      return false;
    }

    if (bytes_read < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }

    total += static_cast<size_t>(bytes_read);
  }

  return true;
}

std::string CurrentExecutableDir()
{
  std::array<char, PATH_MAX> path{};
  const ssize_t length = readlink("/proc/self/exe", path.data(), path.size() - 1);
  if (length <= 0) {
    return {};
  }

  path[static_cast<size_t>(length)] = '\0';
  std::string full_path(path.data());
  const size_t slash = full_path.find_last_of('/');
  if (slash == std::string::npos) {
    return {};
  }

  return full_path.substr(0, slash);
}

rclcpp::QoS BuildPublisherQos(const std::string & reliability, int depth)
{
  const auto history_depth = std::max(depth, 1);
  rclcpp::QoS qos(static_cast<size_t>(history_depth));
  qos.keep_last(static_cast<size_t>(history_depth));
  qos.durability_volatile();

  if (reliability == "best_effort") {
    qos.best_effort();
  } else {
    qos.reliable();
  }

  return qos;
}

double ClampDouble(double value, double min_value, double max_value)
{
  return std::max(min_value, std::min(value, max_value));
}

double ComputeLumaPercentile(const cv::Mat & bgr_image, double percentile)
{
  cv::Mat gray;
  cv::cvtColor(bgr_image, gray, cv::COLOR_BGR2GRAY);

  int hist_size = 256;
  float range[] = {0.0F, 256.0F};
  const float * hist_range = range;
  cv::Mat hist;
  cv::calcHist(&gray, 1, nullptr, cv::Mat(), hist, 1, &hist_size, &hist_range, true, false);

  const double target =
    ClampDouble(percentile, 0.0, 100.0) / 100.0 * static_cast<double>(gray.total());
  double cumulative = 0.0;
  for (int i = 0; i < hist_size; ++i) {
    cumulative += hist.at<float>(i);
    if (cumulative >= target) {
      return static_cast<double>(i);
    }
  }

  return 255.0;
}

cv::Mat ApplyExposureCompensation(
  const cv::Mat & bgr_image,
  double target_mean_luma,
  double target_p95_luma,
  double min_exposure_scale)
{
  cv::Mat gray;
  cv::cvtColor(bgr_image, gray, cv::COLOR_BGR2GRAY);

  const double mean_luma = cv::mean(gray)[0];
  const double p95_luma = ComputeLumaPercentile(bgr_image, 95.0);

  double scale = 1.0;
  if (mean_luma > target_mean_luma) {
    scale = std::min(scale, target_mean_luma / std::max(mean_luma, 1.0));
  }
  if (p95_luma > target_p95_luma) {
    scale = std::min(scale, target_p95_luma / std::max(p95_luma, 1.0));
  }

  scale = std::max(scale, min_exposure_scale);
  if (scale >= 0.99) {
    return bgr_image;
  }

  cv::Mat corrected;
  bgr_image.convertTo(corrected, -1, scale, 0.0);
  return corrected;
}
}  // namespace

class Go2VideoPublisherNode : public rclcpp::Node
{
public:
  Go2VideoPublisherNode()
  : Node("go2_video_publisher"),
    frame_id_(declare_parameter<std::string>("frame_id", "go2_camera")),
    network_interface_(declare_parameter<std::string>("network_interface", "")),
    raw_topic_(declare_parameter<std::string>("raw_topic", "image_raw")),
    compressed_topic_(declare_parameter<std::string>("compressed_topic", "image_raw/compressed")),
    helper_path_(declare_parameter<std::string>("helper_path", "")),
    helper_cyclonedds_uri_(declare_parameter<std::string>("helper_cyclonedds_uri", "")),
    qos_reliability_(declare_parameter<std::string>("qos_reliability", "reliable")),
    qos_depth_(declare_parameter<int>("qos_depth", 5)),
    auto_exposure_compensation_(declare_parameter<bool>("auto_exposure_compensation", true)),
    target_mean_luma_(declare_parameter<double>("target_mean_luma", 140.0)),
    target_p95_luma_(declare_parameter<double>("target_p95_luma", 230.0)),
    min_exposure_scale_(declare_parameter<double>("min_exposure_scale", 0.55)),
    jpeg_quality_(declare_parameter<int>("jpeg_quality", 90)),
    retry_delay_ms_(declare_parameter<int>("retry_delay_ms", 100)),
    timeout_sec_(declare_parameter<double>("timeout_sec", 1.0)),
    publish_raw_(declare_parameter<bool>("publish_raw", false)),
    publish_compressed_(declare_parameter<bool>("publish_compressed", true))
  {
    const auto publisher_qos = BuildPublisherQos(qos_reliability_, qos_depth_);

    if (publish_raw_) {
      raw_publisher_ = create_publisher<sensor_msgs::msg::Image>(
        raw_topic_, publisher_qos);
    }

    if (publish_compressed_) {
      compressed_publisher_ = create_publisher<sensor_msgs::msg::CompressedImage>(
        compressed_topic_, publisher_qos);
    }

    if (!publish_raw_ && !publish_compressed_) {
      RCLCPP_WARN(get_logger(), "Both publish_raw and publish_compressed are false. No topics will be published.");
    }

    if (qos_reliability_ != "reliable" && qos_reliability_ != "best_effort") {
      throw std::runtime_error("qos_reliability must be 'reliable' or 'best_effort'.");
    }

    resolved_helper_path_ = ResolveHelperPath();
    if (resolved_helper_path_.empty()) {
      throw std::runtime_error("Unable to resolve helper executable path.");
    }

    worker_thread_ = std::thread(&Go2VideoPublisherNode::CaptureLoop, this);
  }

  ~Go2VideoPublisherNode() override
  {
    running_ = false;
    StopHelper();

    if (worker_thread_.joinable()) {
      worker_thread_.join();
    }
  }

private:
  std::string ResolveHelperPath() const
  {
    if (!helper_path_.empty()) {
      return helper_path_;
    }

    const std::string executable_dir = CurrentExecutableDir();
    if (executable_dir.empty()) {
      return {};
    }

    return executable_dir + "/go2_video_grabber";
  }

  bool SpawnHelper()
  {
    int pipe_fds[2] = {-1, -1};
    if (pipe(pipe_fds) != 0) {
      RCLCPP_ERROR(get_logger(), "pipe() failed: %s", std::strerror(errno));
      return false;
    }

    const pid_t pid = fork();
    if (pid < 0) {
      RCLCPP_ERROR(get_logger(), "fork() failed: %s", std::strerror(errno));
      close(pipe_fds[0]);
      close(pipe_fds[1]);
      return false;
    }

    if (pid == 0) {
      const int devnull_fd = open("/dev/null", O_WRONLY);
      if (devnull_fd >= 0) {
        dup2(devnull_fd, STDOUT_FILENO);
        dup2(devnull_fd, STDERR_FILENO);
        if (devnull_fd > STDERR_FILENO) {
          close(devnull_fd);
        }
      }

      dup2(pipe_fds[1], kHelperPipeFd);
      close(pipe_fds[0]);
      close(pipe_fds[1]);

      if (helper_cyclonedds_uri_.empty()) {
        unsetenv("CYCLONEDDS_URI");
      } else {
        setenv("CYCLONEDDS_URI", helper_cyclonedds_uri_.c_str(), 1);
      }

      std::vector<std::string> args = {
        resolved_helper_path_,
        "--output-fd", std::to_string(kHelperPipeFd),
        "--timeout-sec", std::to_string(timeout_sec_),
        "--retry-delay-ms", std::to_string(retry_delay_ms_)
      };

      if (!network_interface_.empty()) {
        args.emplace_back("--network-interface");
        args.emplace_back(network_interface_);
      }

      std::vector<char *> argv;
      argv.reserve(args.size() + 1);
      for (auto & arg : args) {
        argv.push_back(const_cast<char *>(arg.c_str()));
      }
      argv.push_back(nullptr);

      execv(resolved_helper_path_.c_str(), argv.data());
      std::fprintf(stderr, "execv(%s) failed: %s\n", resolved_helper_path_.c_str(), std::strerror(errno));
      _exit(127);
    }

    close(pipe_fds[1]);
    helper_fd_ = pipe_fds[0];
    helper_pid_ = pid;

    RCLCPP_INFO(
      get_logger(),
      "Started helper %s with pid %d",
      resolved_helper_path_.c_str(),
      static_cast<int>(helper_pid_));

    return true;
  }

  void StopHelper()
  {
    if (helper_fd_ >= 0) {
      close(helper_fd_);
      helper_fd_ = -1;
    }

    if (helper_pid_ <= 0) {
      return;
    }

    kill(helper_pid_, SIGTERM);

    int status = 0;
    const pid_t wait_result = waitpid(helper_pid_, &status, 0);
    if (wait_result < 0 && errno != ECHILD) {
      RCLCPP_WARN(get_logger(), "waitpid(%d) failed: %s", static_cast<int>(helper_pid_), std::strerror(errno));
    }

    helper_pid_ = -1;
  }

  bool ReadFrame(std::vector<uint8_t> & jpeg_buffer)
  {
    uint32_t frame_size = 0;
    if (!ReadExact(helper_fd_, &frame_size, sizeof(frame_size))) {
      return false;
    }

    if (frame_size == 0 || frame_size > kMaxFrameSizeBytes) {
      RCLCPP_ERROR(
        get_logger(),
        "Received invalid frame size %u from helper.",
        frame_size);
      return false;
    }

    jpeg_buffer.resize(frame_size);
    return ReadExact(helper_fd_, jpeg_buffer.data(), jpeg_buffer.size());
  }

  void CaptureLoop()
  {
    std::vector<uint8_t> jpeg_buffer;
    std::vector<uint8_t> output_jpeg_buffer;
    bool logged_first_frame = false;

    while (rclcpp::ok() && running_) {
      if (helper_pid_ <= 0 && !SpawnHelper()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(retry_delay_ms_));
        continue;
      }

      if (!ReadFrame(jpeg_buffer)) {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 2000, "Helper disconnected. Restarting helper.");
        StopHelper();
        std::this_thread::sleep_for(std::chrono::milliseconds(retry_delay_ms_));
        continue;
      }

      const rclcpp::Time stamp = now();

      cv::Mat publish_image;
      bool have_publish_image = false;

      if (auto_exposure_compensation_ || publish_raw_) {
        const cv::Mat encoded(1, static_cast<int>(jpeg_buffer.size()), CV_8UC1, jpeg_buffer.data());
        const cv::Mat decoded = cv::imdecode(encoded, cv::IMREAD_COLOR);

        if (decoded.empty()) {
          RCLCPP_WARN_THROTTLE(
            get_logger(), *get_clock(), 2000, "Failed to decode JPEG frame from helper.");
          continue;
        }

        if (auto_exposure_compensation_) {
          publish_image = ApplyExposureCompensation(
            decoded,
            target_mean_luma_,
            target_p95_luma_,
            min_exposure_scale_);
        } else {
          publish_image = decoded;
        }
        have_publish_image = true;
      }

      if (publish_compressed_ && compressed_publisher_) {
        sensor_msgs::msg::CompressedImage compressed_msg;
        compressed_msg.header.stamp = stamp;
        compressed_msg.header.frame_id = frame_id_;
        compressed_msg.format = "jpeg";

        if (have_publish_image && auto_exposure_compensation_) {
          const std::vector<int> encode_params = {cv::IMWRITE_JPEG_QUALITY, jpeg_quality_};
          if (!cv::imencode(".jpg", publish_image, output_jpeg_buffer, encode_params)) {
            RCLCPP_WARN_THROTTLE(
              get_logger(), *get_clock(), 2000, "Failed to encode compensated JPEG frame.");
            continue;
          }
          compressed_msg.data = output_jpeg_buffer;
        } else {
          compressed_msg.data = jpeg_buffer;
        }
        compressed_publisher_->publish(std::move(compressed_msg));
      }

      if (publish_raw_ && raw_publisher_) {
        sensor_msgs::msg::Image image_msg;
        image_msg.header.stamp = stamp;
        image_msg.header.frame_id = frame_id_;
        image_msg.height = static_cast<uint32_t>(publish_image.rows);
        image_msg.width = static_cast<uint32_t>(publish_image.cols);
        image_msg.encoding = "bgr8";
        image_msg.is_bigendian = false;
        image_msg.step = static_cast<sensor_msgs::msg::Image::_step_type>(publish_image.step);

        const auto * start = publish_image.ptr<uint8_t>(0);
        const auto * end = start + (publish_image.step * publish_image.rows);
        image_msg.data.assign(start, end);

        raw_publisher_->publish(std::move(image_msg));
      }

      if (!logged_first_frame) {
        logged_first_frame = true;
        if (publish_raw_ && publish_compressed_) {
          RCLCPP_INFO(
            get_logger(),
            "Publishing Go2 images on %s and %s with %s QoS",
            raw_topic_.c_str(),
            compressed_topic_.c_str(),
            qos_reliability_.c_str());
        } else if (publish_raw_) {
          RCLCPP_INFO(
            get_logger(),
            "Publishing Go2 images on %s with %s QoS",
            raw_topic_.c_str(),
            qos_reliability_.c_str());
        } else if (publish_compressed_) {
          RCLCPP_INFO(
            get_logger(),
            "Publishing Go2 images on %s with %s QoS",
            compressed_topic_.c_str(),
            qos_reliability_.c_str());
        }
      }
    }
  }

  std::string frame_id_;
  std::string network_interface_;
  std::string raw_topic_;
  std::string compressed_topic_;
  std::string helper_path_;
  std::string helper_cyclonedds_uri_;
  std::string qos_reliability_;
  std::string resolved_helper_path_;
  int qos_depth_;
  bool auto_exposure_compensation_;
  double target_mean_luma_;
  double target_p95_luma_;
  double min_exposure_scale_;
  int jpeg_quality_;
  int retry_delay_ms_;
  double timeout_sec_;
  bool publish_raw_;
  bool publish_compressed_;
  std::atomic_bool running_{true};
  pid_t helper_pid_{-1};
  int helper_fd_{-1};
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr raw_publisher_;
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr compressed_publisher_;
  std::thread worker_thread_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);

  try {
    auto node = std::make_shared<Go2VideoPublisherNode>();
    rclcpp::spin(node);
  } catch (const std::exception & ex) {
    RCLCPP_FATAL(rclcpp::get_logger("go2_video_publisher"), "Unhandled exception: %s", ex.what());
    rclcpp::shutdown();
    return 1;
  }

  rclcpp::shutdown();
  return 0;
}
