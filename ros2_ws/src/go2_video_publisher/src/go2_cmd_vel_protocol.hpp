#pragma once

#include <cstdint>

namespace go2_cmd_vel
{
constexpr uint32_t kCommandMagic = 0x47563231U;

struct CommandPacket
{
  uint32_t magic{kCommandMagic};
  float linear_x{0.0F};
  float linear_y{0.0F};
  float angular_z{0.0F};
};

static_assert(sizeof(CommandPacket) == 16, "CommandPacket layout changed unexpectedly.");
}  // namespace go2_cmd_vel
