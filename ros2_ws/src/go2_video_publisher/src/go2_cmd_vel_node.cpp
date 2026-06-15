#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <geometry_msgs/msg/twist.hpp>
#include <rclcpp/rclcpp.hpp>

#include "go2_cmd_vel_protocol.hpp"

namespace
{
constexpr int kHelperPipeFd = 3;

bool WriteExact(int fd, const void * buffer, size_t size)
{
  const auto * data = static_cast<const uint8_t *>(buffer);
  size_t total = 0;

  while (total < size) {
    const ssize_t bytes_written = write(fd, data + total, size - total);
    if (bytes_written < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }

    total += static_cast<size_t>(bytes_written);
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

double ClampValue(double value, double min_value, double max_value)
{
  return std::max(min_value, std::min(value, max_value));
}
}  // namespace

class Go2CmdVelNode : public rclcpp::Node
{
public:
  Go2CmdVelNode()
  : Node("go2_cmd_vel_bridge"),
    cmd_topic_(declare_parameter<std::string>("cmd_topic", "cmd_vel")),
    network_interface_(declare_parameter<std::string>("network_interface", "")),
    helper_path_(declare_parameter<std::string>("helper_path", "")),
    helper_cyclonedds_uri_(declare_parameter<std::string>("helper_cyclonedds_uri", "")),
    cmd_timeout_sec_(declare_parameter<double>("cmd_timeout_sec", 1.0)),
    control_period_ms_(declare_parameter<int>("control_period_ms", 50)),
    retry_delay_ms_(declare_parameter<int>("retry_delay_ms", 200)),
    max_linear_x_(declare_parameter<double>("max_linear_x", 0.5)),
    max_linear_y_(declare_parameter<double>("max_linear_y", 0.5)),
    max_angular_z_(declare_parameter<double>("max_angular_z", 1.0)),
    stand_up_on_start_(declare_parameter<bool>("stand_up_on_start", false))
  {
    resolved_helper_path_ = ResolveHelperPath();
    if (resolved_helper_path_.empty()) {
      throw std::runtime_error("Unable to resolve cmd_vel helper executable path.");
    }

    subscription_ = create_subscription<geometry_msgs::msg::Twist>(
      cmd_topic_,
      rclcpp::QoS(10),
      std::bind(&Go2CmdVelNode::HandleTwist, this, std::placeholders::_1));

    timer_ = create_wall_timer(
      std::chrono::milliseconds(std::max(20, std::min(control_period_ms_, retry_delay_ms_))),
      std::bind(&Go2CmdVelNode::PumpHelper, this));
  }

  ~Go2CmdVelNode() override
  {
    running_ = false;
    SendZeroCommand();
    StopHelper();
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

    return executable_dir + "/go2_cmd_vel_helper";
  }

  void HandleTwist(const geometry_msgs::msg::Twist::SharedPtr message)
  {
    std::lock_guard<std::mutex> lock(command_mutex_);
    latest_command_.magic = go2_cmd_vel::kCommandMagic;
    latest_command_.linear_x = static_cast<float>(ClampValue(message->linear.x, -max_linear_x_, max_linear_x_));
    latest_command_.linear_y = static_cast<float>(ClampValue(message->linear.y, -max_linear_y_, max_linear_y_));
    latest_command_.angular_z = static_cast<float>(ClampValue(message->angular.z, -max_angular_z_, max_angular_z_));
    ++latest_command_seq_;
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

      dup2(pipe_fds[0], kHelperPipeFd);
      close(pipe_fds[0]);
      close(pipe_fds[1]);

      if (helper_cyclonedds_uri_.empty()) {
        unsetenv("CYCLONEDDS_URI");
      } else {
        setenv("CYCLONEDDS_URI", helper_cyclonedds_uri_.c_str(), 1);
      }

      std::vector<std::string> args = {
        resolved_helper_path_,
        "--input-fd", std::to_string(kHelperPipeFd),
        "--timeout-sec", std::to_string(cmd_timeout_sec_),
        "--control-period-ms", std::to_string(control_period_ms_)
      };

      if (!network_interface_.empty()) {
        args.emplace_back("--network-interface");
        args.emplace_back(network_interface_);
      }

      if (stand_up_on_start_) {
        args.emplace_back("--stand-up-on-start");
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

    close(pipe_fds[0]);
    helper_fd_ = pipe_fds[1];
    helper_pid_ = pid;
    last_sent_seq_ = 0;

    RCLCPP_INFO(
      get_logger(),
      "Started cmd_vel helper %s with pid %d",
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

  void SendZeroCommand()
  {
    if (helper_fd_ < 0) {
      return;
    }

    const go2_cmd_vel::CommandPacket stop_packet{};
    WriteExact(helper_fd_, &stop_packet, sizeof(stop_packet));
  }

  void PumpHelper()
  {
    if (!running_ || !rclcpp::ok()) {
      return;
    }

    if (helper_pid_ <= 0) {
      if (!SpawnHelper()) {
        return;
      }
    }

    go2_cmd_vel::CommandPacket packet{};
    uint32_t command_seq = 0;

    {
      std::lock_guard<std::mutex> lock(command_mutex_);
      command_seq = latest_command_seq_;
      if (command_seq == 0 || command_seq == last_sent_seq_) {
        return;
      }
      packet = latest_command_;
    }

    if (!WriteExact(helper_fd_, &packet, sizeof(packet))) {
      RCLCPP_WARN(get_logger(), "Failed to write cmd_vel packet to helper. Restarting helper.");
      StopHelper();
      return;
    }

    last_sent_seq_ = command_seq;
  }

  std::string cmd_topic_;
  std::string network_interface_;
  std::string helper_path_;
  std::string helper_cyclonedds_uri_;
  std::string resolved_helper_path_;
  double cmd_timeout_sec_;
  int control_period_ms_;
  int retry_delay_ms_;
  double max_linear_x_;
  double max_linear_y_;
  double max_angular_z_;
  bool stand_up_on_start_;
  std::atomic_bool running_{true};
  pid_t helper_pid_{-1};
  int helper_fd_{-1};
  std::mutex command_mutex_;
  go2_cmd_vel::CommandPacket latest_command_{};
  uint32_t latest_command_seq_{0};
  uint32_t last_sent_seq_{0};
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr subscription_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);

  try {
    auto node = std::make_shared<Go2CmdVelNode>();
    rclcpp::spin(node);
  } catch (const std::exception & ex) {
    RCLCPP_FATAL(rclcpp::get_logger("go2_cmd_vel_bridge"), "Unhandled exception: %s", ex.what());
    rclcpp::shutdown();
    return 1;
  }

  rclcpp::shutdown();
  return 0;
}
