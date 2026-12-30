// SPDX-License-Identifier: Apache-2.0
// One shuffle over a part of a warp, by the cases of check.py. nvcc compiles this for a GPU, and the host compiler for the emulator or for reference.h.
#pragma once
#include <stdint.h>

/* One call of each lane. mask 0: this lane does not call. Bit i of `ended`: lane i has ended before it. `other` is a wrong operand that still names a lane that calls. */
struct Case {
  uint32_t mask[32];
  uint32_t operand[32];
  uint32_t other[32];
  uint64_t value[32];
  uint32_t ended, width;
};
constexpr uint32_t kRounds = 4, kUnset = 0xDEADBEEFu;  // a block has one warp, and four cases in turn
enum Way { INDEX, UP, DOWN, XOR, WAYS };
enum Type { U32, F32, U64, F64, TYPES };
#ifndef SHUFFLES  // host.cpp has its own where the emulator lacks some
#define SHUFFLES
#define SHUFFLE_INDEX(m, v, o, w) __shfl_sync(m, v, int(o), w)
#define SHUFFLE_UP(m, v, o, w) __shfl_up_sync(m, v, o, w)
#define SHUFFLE_DOWN(m, v, o, w) __shfl_down_sync(m, v, o, w)
#define SHUFFLE_XOR(m, v, o, w) __shfl_xor_sync(m, v, int(o), w)
#endif

template <class To, class From>
__device__ inline To as(From v) {
  union { From from; To to; } u;
  u.from = v;
  return u.to;
}
template <class T>
__device__ inline T shuffled(uint32_t way, uint32_t mask, T v, uint32_t operand, int width) {
  switch (way) {
    case INDEX: return SHUFFLE_INDEX(mask, v, operand, width);
    case UP: return SHUFFLE_UP(mask, v, operand, width);
    case DOWN: return SHUFFLE_DOWN(mask, v, operand, width);
    default: return SHUFFLE_XOR(mask, v, operand, width);
  }
}
/* Two words for each lane: the low and the high half of what it got. `op` is 4 * way + type. */
__global__ void partial(const Case* cases, uint32_t* out, uint32_t op) {
  const uint32_t lane = threadIdx.x, way = op / TYPES;
  for (uint32_t r = 0; r < kRounds; ++r) {
    const uint32_t i = blockIdx.x * kRounds + r;
    const Case& c = cases[i];
    if (c.ended >> lane & 1u) return;
    const uint32_t mask = c.mask[lane];
    if (!mask) continue;
#ifdef WRONG_LANE
    const uint32_t o = c.other[lane];
#else
    const uint32_t o = c.operand[lane];
#endif
    const uint64_t v = c.value[lane];
    const int width = int(c.width);
    uint32_t low = kUnset, high = kUnset;
    switch (op % TYPES) {
      case U32: low = shuffled(way, mask, uint32_t(v), o, width); break;
      case F32: low = as<uint32_t>(shuffled(way, mask, as<float>(uint32_t(v)), o, width)); break;
      case U64: { const unsigned long long a = shuffled(way, mask, (unsigned long long)v, o, width); low = uint32_t(a), high = uint32_t(a >> 32); break; }
      default: { const uint64_t a = as<uint64_t>(shuffled(way, mask, as<double>(v), o, width)); low = uint32_t(a), high = uint32_t(a >> 32); }
    }
    out[64 * i + 2 * lane] = low;
    out[64 * i + 2 * lane + 1] = high;
  }
}
