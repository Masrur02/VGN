#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <thread>

#include <csignal>
#include <cstdio>
#include <cstdlib>

#include <unistd.h>

#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/go2/sport/sport_client.hpp>

#include "go2_cmd_vel_protocol.hpp"

namespace
{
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

bool IsZeroCommand(const go2_cmd_vel::CommandPacket & packet)
{
  constexpr float kEpsilon = 1e-4F;
  return std::abs(packet.linear_x) < kEpsilon &&
         std::abs(packet.linear_y) < kEpsilon &&
         std::abs(packet.angular_z) < kEpsilon;
}
}  // namespace

struct SharedCommandState
{
  std::mutex mutex;
  go2_cmd_vel::CommandPacket latest_command{};
  bool has_command{false};
  bool disconnected{false};
  std::chrono::steady_clock::time_point last_update{};
};

int main(int argc, char ** argv)
{
  int input_fd = STDIN_FILENO;
  int domain_id = 0;
  int control_period_ms = 50;
  double timeout_sec = 1.0;
  bool stand_up_on_start = false;
  std::string network_interface;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--domain-id" && i + 1 < argc) {
      domain_id = std::stoi(argv[++i]);
    } else if (arg == "--input-fd" && i + 1 < argc) {
      input_fd = std::stoi(argv[++i]);
    } else if (arg == "--network-interface" && i + 1 < argc) {
      network_interface = argv[++i];
    } else if (arg == "--timeout-sec" && i + 1 < argc) {
      timeout_sec = std::stod(argv[++i]);
    } else if (arg == "--control-period-ms" && i + 1 < argc) {
      control_period_ms = std::stoi(argv[++i]);
    } else if (arg == "--stand-up-on-start") {
      stand_up_on_start = true;
    }
  }

  std::signal(SIGPIPE, SIG_IGN);

  if (network_interface.empty()) {
    unitree::robot::ChannelFactory::Instance()->Init(domain_id);
  } else {
    unitree::robot::ChannelFactory::Instance()->Init(domain_id, network_interface);
  }

  unitree::robot::go2::SportClient sport_client;
  sport_client.SetTimeout(10.0F);
  sport_client.Init();

  if (stand_up_on_start) {
    sport_client.StandUp();
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }

  sport_client.StopMove();

  SharedCommandState shared_state;
  std::thread reader_thread([&shared_state, input_fd]() {
    while (true) {
      go2_cmd_vel::CommandPacket packet{};
      if (!ReadExact(input_fd, &packet, sizeof(packet))) {
        std::lock_guard<std::mutex> lock(shared_state.mutex);
        shared_state.disconnected = true;
        return;
      }

      if (packet.magic != go2_cmd_vel::kCommandMagic) {
        continue;
      }

      std::lock_guard<std::mutex> lock(shared_state.mutex);
      shared_state.latest_command = packet;
      shared_state.has_command = true;
      shared_state.last_update = std::chrono::steady_clock::now();
    }
  });

  bool moving = false;
  const auto timeout = std::chrono::duration<double>(timeout_sec);

  while (true) {
    go2_cmd_vel::CommandPacket latest_command{};
    bool has_command = false;
    bool disconnected = false;
    std::chrono::steady_clock::time_point last_update{};

    {
      std::lock_guard<std::mutex> lock(shared_state.mutex);
      latest_command = shared_state.latest_command;
      has_command = shared_state.has_command;
      disconnected = shared_state.disconnected;
      last_update = shared_state.last_update;
    }

    const auto now = std::chrono::steady_clock::now();
    const bool stale = !has_command || ((now - last_update) > timeout);

    if (stale || IsZeroCommand(latest_command)) {
      if (moving) {
        sport_client.StopMove();
        moving = false;
      }
    } else {
      sport_client.Move(latest_command.linear_x, latest_command.linear_y, latest_command.angular_z);
      moving = true;
    }

    if (disconnected) {
      break;
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(std::max(control_period_ms, 1)));
  }

  sport_client.StopMove();

  if (reader_thread.joinable()) {
    reader_thread.join();
  }

  unitree::robot::ChannelFactory::Instance()->Release();
  return 0;
}
