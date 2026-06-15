#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/go2/video/video_client.hpp>

namespace
{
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
}  // namespace

int main(int argc, char ** argv)
{
  int domain_id = 0;
  int output_fd = STDOUT_FILENO;
  int retry_delay_ms = 100;
  double timeout_sec = 1.0;
  std::string network_interface;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--domain-id" && i + 1 < argc) {
      domain_id = std::stoi(argv[++i]);
    } else if (arg == "--output-fd" && i + 1 < argc) {
      output_fd = std::stoi(argv[++i]);
    } else if (arg == "--network-interface" && i + 1 < argc) {
      network_interface = argv[++i];
    } else if (arg == "--timeout-sec" && i + 1 < argc) {
      timeout_sec = std::stod(argv[++i]);
    } else if (arg == "--retry-delay-ms" && i + 1 < argc) {
      retry_delay_ms = std::stoi(argv[++i]);
    }
  }

  std::signal(SIGPIPE, SIG_IGN);

  if (network_interface.empty()) {
    unitree::robot::ChannelFactory::Instance()->Init(domain_id);
  } else {
    unitree::robot::ChannelFactory::Instance()->Init(domain_id, network_interface);
  }

  unitree::robot::go2::VideoClient video_client;
  video_client.SetTimeout(static_cast<float>(timeout_sec));
  video_client.Init();

  std::vector<uint8_t> jpeg_buffer;
  size_t bad_alloc_count = 0;
  size_t exception_count = 0;

  while (true) {
    try {
      const int32_t ret = video_client.GetImageSample(jpeg_buffer);
      if (ret != 0 || jpeg_buffer.empty()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(retry_delay_ms));
        continue;
      }

      if (jpeg_buffer.size() > std::numeric_limits<uint32_t>::max()) {
        std::fprintf(stderr, "Frame too large: %zu bytes\n", jpeg_buffer.size());
        std::this_thread::sleep_for(std::chrono::milliseconds(retry_delay_ms));
        continue;
      }

      const uint32_t frame_size = static_cast<uint32_t>(jpeg_buffer.size());
      if (!WriteExact(output_fd, &frame_size, sizeof(frame_size)) ||
          !WriteExact(output_fd, jpeg_buffer.data(), jpeg_buffer.size()))
      {
        break;
      }
    } catch (const std::bad_alloc & ex) {
      ++bad_alloc_count;
      if (bad_alloc_count == 1 || (bad_alloc_count % 100) == 0) {
        std::fprintf(stderr, "bad_alloc caught: %s (count=%zu)\n", ex.what(), bad_alloc_count);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(retry_delay_ms));
    } catch (const std::exception & ex) {
      ++exception_count;
      if (exception_count == 1 || (exception_count % 100) == 0) {
        std::fprintf(stderr, "exception caught: %s (count=%zu)\n", ex.what(), exception_count);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(retry_delay_ms));
    }
  }

  unitree::robot::ChannelFactory::Instance()->Release();
  return 0;
}
