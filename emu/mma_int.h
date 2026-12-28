// SPDX-License-Identifier: Apache-2.0
// Opt in by including this header. Integer and binary matrix multiply-accumulate
// instructions (m16n8k32 u8/s8, m16n8k64 s4/u4, m16n8k256 b1) outside API 1.
#ifndef CUDA_EMU_MMA_INT_H
#define CUDA_EMU_MMA_INT_H

#include "cuda_emu.h"

namespace emu::mma_int {
namespace detail {

inline int byte(uint32_t word, unsigned i, bool is_signed) {
  const int v = static_cast<int>((word >> (8u * i)) & 0xFFu);
  return (is_signed && v >= 128) ? v - 256 : v;
}

inline int nibble(uint32_t word, unsigned i, bool is_signed) {
  const int v = static_cast<int>((word >> (4u * i)) & 0xFu);
  return (is_signed && v >= 8) ? v - 16 : v;
}

template <bool SignedA, bool SignedB>
inline void k32_warp(Lane* const lanes[32]) {
  int a[16][32], b[8][32];
  for (unsigned lane = 0; lane < 32; ++lane) {
    const uint32_t* in = lanes[lane]->in;
    const unsigned g = lane / 4;
    for (unsigned half = 0; half < 2; ++half) {
      for (unsigned i = 0; i < 4; ++i) {
        const unsigned k = 16 * half + 4 * (lane % 4) + i;
        a[g][k] = byte(in[2 * half], i, SignedA);
        a[g + 8][k] = byte(in[2 * half + 1], i, SignedA);
        b[g][k] = byte(in[4 + half], i, SignedB);
      }
    }
  }
  for (unsigned lane = 0; lane < 32; ++lane) {
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned row = lane / 4 + 8 * (j / 2);
      const unsigned col = 2 * (lane % 4) + j % 2;
      uint32_t sum = lanes[lane]->in[6 + j];
      for (unsigned k = 0; k < 32; ++k) sum += static_cast<uint32_t>(a[row][k] * b[col][k]);
      lanes[lane]->out[j] = sum;
    }
  }
}

template <bool SignedA, bool SignedB>
inline void k64_warp(Lane* const lanes[32]) {
  int a[16][64], b[8][64];
  for (unsigned lane = 0; lane < 32; ++lane) {
    const uint32_t* in = lanes[lane]->in;
    const unsigned g = lane / 4;
    for (unsigned half = 0; half < 2; ++half) {
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned k = 32 * half + 8 * (lane % 4) + i;
        a[g][k] = nibble(in[2 * half], i, SignedA);
        a[g + 8][k] = nibble(in[2 * half + 1], i, SignedA);
        b[g][k] = nibble(in[4 + half], i, SignedB);
      }
    }
  }
  for (unsigned lane = 0; lane < 32; ++lane) {
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned row = lane / 4 + 8 * (j / 2);
      const unsigned col = 2 * (lane % 4) + j % 2;
      uint32_t sum = lanes[lane]->in[6 + j];
      for (unsigned k = 0; k < 64; ++k) sum += static_cast<uint32_t>(a[row][k] * b[col][k]);
      lanes[lane]->out[j] = sum;
    }
  }
}

template <bool AndOp>
inline void b1_warp(Lane* const lanes[32]) {
  uint32_t a[16][8], b[8][8];
  for (unsigned lane = 0; lane < 32; ++lane) {
    const uint32_t* in = lanes[lane]->in;
    const unsigned g = lane / 4, t = lane % 4;
    for (unsigned half = 0; half < 2; ++half) {
      a[g][4 * half + t] = in[2 * half];
      a[g + 8][4 * half + t] = in[2 * half + 1];
      b[g][4 * half + t] = in[4 + half];
    }
  }
  for (unsigned lane = 0; lane < 32; ++lane) {
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned row = lane / 4 + 8 * (j / 2);
      const unsigned col = 2 * (lane % 4) + j % 2;
      uint32_t sum = lanes[lane]->in[6 + j];
      for (unsigned k = 0; k < 8; ++k)
        sum += static_cast<uint32_t>(__builtin_popcount(AndOp ? (a[row][k] & b[col][k]) : (a[row][k] ^ b[col][k])));
      lanes[lane]->out[j] = sum;
    }
  }
}

inline bool valid(const void* ptr) { return ptr && reinterpret_cast<uintptr_t>(ptr) % 4 == 0; }

inline void run(WarpFn fn, int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4], const char* name) {
  static_assert(sizeof(int) == 4 && ~0 == -1, "s32 requires 32-bit two's complement int");
  if (!B.cur) stop(name);
  if (!valid(d) || !valid(a) || !valid(b) || !valid(c)) stop("mma_int needs aligned nonnull fragments");
  uint32_t in[10];
  memcpy(in, a, 16);
  memcpy(in + 4, b, 8);
  memcpy(in + 6, c, 16);
  memcpy(d, warp_op(fn, in, 10).out, 16);
}

}  // namespace detail

/* All operands are captured before D is written, so D may alias C. */
inline void u8s8(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  detail::run(detail::k32_warp<false, true>, d, a, b, c, "mma_int::u8s8 outside a running fiber");
}
inline void s8u8(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  detail::run(detail::k32_warp<true, false>, d, a, b, c, "mma_int::s8u8 outside a running fiber");
}
inline void u8u8(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  detail::run(detail::k32_warp<false, false>, d, a, b, c, "mma_int::u8u8 outside a running fiber");
}
inline void s4s4(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  detail::run(detail::k64_warp<true, true>, d, a, b, c, "mma_int::s4s4 outside a running fiber");
}
inline void u4s4(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  detail::run(detail::k64_warp<false, true>, d, a, b, c, "mma_int::u4s4 outside a running fiber");
}
inline void s4u4(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  detail::run(detail::k64_warp<true, false>, d, a, b, c, "mma_int::s4u4 outside a running fiber");
}
inline void u4u4(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  detail::run(detail::k64_warp<false, false>, d, a, b, c, "mma_int::u4u4 outside a running fiber");
}
inline void bmma_xor(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  detail::run(detail::b1_warp<false>, d, a, b, c, "mma_int::bmma_xor outside a running fiber");
}
inline void bmma_and(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  detail::run(detail::b1_warp<true>, d, a, b, c, "mma_int::bmma_and outside a running fiber");
}

}  // namespace emu::mma_int

#endif
