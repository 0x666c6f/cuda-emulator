// SPDX-License-Identifier: Apache-2.0
// min and max of two numbers of one type that is narrower than an int: the same text for the GPU and the emulator. For each pair the answer, the same variable with 100 added, and the type of the answer.
#pragma once
#include <stdint.h>
#ifdef __CUDACC__
#define BOTH __host__ __device__
#else
#define BOTH
#endif

// X(number, function, type)
#define FORMS(X)                                                                                                                     \
  X(0, min, bool) X(1, max, bool) X(2, min, char) X(3, max, char) X(4, min, signed char) X(5, max, signed char)                      \
  X(6, min, unsigned char) X(7, max, unsigned char) X(8, min, short) X(9, max, short) X(10, min, unsigned short) X(11, max, unsigned short)
constexpr int kForms = 12;
constexpr uint32_t kPairs = 1u << 16;  // 256 numbers with each other

// All 256 numbers of 8 bits. Of those of 16 bits the limits and each 257th.
template <class T> BOTH inline T number(uint32_t i) {
  const uint32_t limit = i == 1 ? 0x7FFFu : i == 2 ? 0x8000u : i == 3 ? 1u : i == 4 ? 0xFFFEu : i * 257u;
  return T(sizeof(T) == 2 ? limit : i);
}
template <> BOTH inline bool number<bool>(uint32_t i) { return i & 1u; }

struct Words { uint32_t answer, more, type; };  // type: its size, and 256 if it has a sign
template <class R> BOTH inline Words words(R r) {
  Words w = {uint32_t(int(r)), 0, uint32_t(sizeof(R)) + (R(-1) < R(0) ? 256u : 0u)};
  r += 100;
  w.more = uint32_t(int(r));
  return w;
}
