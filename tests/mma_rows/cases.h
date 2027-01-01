// SPDX-License-Identifier: Apache-2.0
// What each lane brings: the address of its row, four registers, and the shared memory of the block. Whole numbers only, the same for a GB10's host and a CPU.
#ifndef MMA_ROWS_CASES_H
#define MMA_ROWS_CASES_H

#include <stdint.h>
#include <string.h>

#include "mma_forms.h"

namespace cases {

constexpr uint32_t kBytes = 2048, kCases = 64;
struct Case {
  uint32_t offset[32], r[32][4];
  uint8_t shared[kBytes];
};
struct Result {
  uint32_t r[32][4];
  uint8_t shared[kBytes];
};

inline uint64_t next(uint64_t& s) {
  uint64_t z = (s += 0x9E3779B97F4A7C15u);
  z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9u;
  z = (z ^ z >> 27) * 0x94D049BB133111EBu;
  return z ^ z >> 31;
}
// The rows lie in a mixed order, side by side or apart. A lane that gives no row has an address far outside, but with kIdle in the seed that of a place of its own, as good as a row. Several lanes load the
// same row in every fourth case.
constexpr uint64_t kIdle = 1ull << 32, kIdleWrites = 1ull << 33;  // the second for the control in check.cpp
inline void make(const emu::mma::Rows& f, uint32_t number, uint64_t seed, Case& c) {
  uint64_t s = (seed & ~kIdleWrites) * 1000003u + number;
  uint32_t order[32];
  for (uint32_t i = 0; i < 32; i++) order[i] = i;
  for (uint32_t i = 31; i > 0; i--) {
    const uint32_t j = uint32_t(next(s) % (i + 1)), t = order[i];
    order[i] = order[j], order[j] = t;
  }
  const uint32_t step = uint32_t(f.bytes()) * (1 + number % 3);
  for (uint32_t i = 0; i < 32; i++) {
    c.offset[i] = i < uint32_t(f.addresses()) ? step * order[i] : seed & kIdle ? step * order[i] : 0x40000001u + i;
    if (number % 4 == 3 && f.what == emu::mma::Rows::load && i < uint32_t(f.addresses())) c.offset[i] = step * (order[i] / 5);
    for (uint32_t& x : c.r[i]) x = uint32_t(next(s));
  }
  for (uint32_t i = 0; i < kBytes; i += 8) {
    const uint64_t x = next(s);
    memcpy(c.shared + i, &x, 8);
  }
}

}  // namespace cases
#endif
