// SPDX-License-Identifier: Apache-2.0
// The race check has the clocks of one block, so it refuses blocks side by side.
#include "cuda_builtins.h"
#include "shared_races.h"

#include "../atomics_fence/cases.h"

alignas(128) static thread_local uint8_t region[8192];

int main() {
  const auto own = [] { emu::shared_region(region, sizeof region); };
  own();
  const auto run = [] { emu::run_grid(4, 32, 128, [] { ((uint32_t*)region)[threadIdx.x] = blockIdx.x; __syncthreads(); }); };
  one("one block after the other", nullptr, run);
  one("blocks side by side", "the race check does not follow blocks side by side", [&] { emu::blocks_together(2, own); run(); });
  one("the setting taken back", nullptr, [&] { emu::blocks_together(2, own); emu::blocks_together(1); run(); });
  return told();
}
