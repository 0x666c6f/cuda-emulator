/* api.h — which interface this is, and a check of a caller's build against the library's.
 *
 * API: the names and types that docs/CUDA_SCOPE.md and tests/api.cpp list. A name more keeps the number; a name less, or
 * another type or meaning, takes the next one.
 * ABI: what a caller and the built library share in memory. The device names of cuda_builtins.h read emu::B in place, so
 * that a caller with another layout reads the wrong bytes without a message. require_build() gives it one where the
 * numbers or kLayout differ, or where the caller fuses a product and a sum. It sees no other difference, and only the
 * source file it is called in. Call it before the first run_grid, in every file that includes a kernel. */
#ifndef SPARKPLUG_CUDA_EMULATOR_API_H
#define SPARKPLUG_CUDA_EMULATOR_API_H

#include <stddef.h>

#include "cuda_emu.h"

#define SPARKPLUG_CUDA_EMULATOR_API 1
#define SPARKPLUG_CUDA_EMULATOR_ABI 2

/* The library's own emu::kLayout: writes the first n words, returns how many it has. */
extern "C" uint32_t sparkplug_cuda_emulator_layout(uint32_t* words, uint32_t n);

namespace emu {

/* Of this file's build alone. No object is made and no function is shared: the linker keeps one copy of an inline
 * constructor, and that one may be of the other layout. */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Winvalid-offsetof" /* GNU C++ has it for these types too */
static constexpr uint32_t kLayout[] = {
    SPARKPLUG_CUDA_EMULATOR_API, SPARKPLUG_CUDA_EMULATOR_ABI,
    sizeof(Lane), sizeof(Copy), sizeof(Fiber), sizeof(Block), sizeof(std::function<void()>),
    offsetof(Fiber, state), offsetof(Fiber, tid), offsetof(Fiber, lane), offsetof(Fiber, copies), offsetof(Fiber, group),
    offsetof(Fiber, barrier),
    offsetof(Block, cur), offsetof(Block, grid), offsetof(Block, dims), offsetof(Block, idx), offsetof(Block, rng),
    offsetof(Block, sm), offsetof(Block, sm_size)};
#pragma GCC diagnostic pop

/* A product and the sum behind it have two roundings on the device, and one where the host compiler fuses them. */
static inline bool fuses() {
  volatile float a = 1.0f + 0x1p-12f, c = -(1.0f + 0x1p-11f);
  const float x = a, y = a, z = c;
  return x * y + z != 0.0f;
}

static inline void require_build() {
  constexpr uint32_t n = sizeof kLayout / sizeof kLayout[0];
  uint32_t built[n] = {};
  if (sparkplug_cuda_emulator_layout(built, n) != n || memcmp(kLayout, built, sizeof built) != 0)
    stop("the library was built with other headers or another C++ library layout than its caller");
  if (fuses()) stop("the caller is built without -ffp-contract=off");
}

}  // namespace emu

#endif
