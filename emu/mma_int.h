// SPDX-License-Identifier: Apache-2.0
// Opt in by including this header. Integer and binary matrix multiply-accumulate
// instructions (m16n8k32 u8/s8, m16n8k64 s4/u4, optional .satfinite, m16n8k256 b1,
// and sparse m16n8k64 s8) outside API 1.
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

template <bool SignedA, bool SignedB, bool Sat = false>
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
      if constexpr (Sat) {
        // Ada (sm_89) saturates in two sequential K/2 passes (2 x K=16 for m16n8k32).
        int64_t acc = static_cast<int32_t>(lanes[lane]->in[6 + j]);
        for (unsigned p = 0; p < 2; ++p) {
          for (unsigned k = 0; k < 16; ++k) acc += static_cast<int64_t>(a[row][p * 16 + k]) * static_cast<int64_t>(b[col][p * 16 + k]);
          if (acc > INT32_MAX) acc = INT32_MAX;
          if (acc < INT32_MIN) acc = INT32_MIN;
        }
        lanes[lane]->out[j] = static_cast<uint32_t>(static_cast<int32_t>(acc));
      } else {
        uint32_t sum = lanes[lane]->in[6 + j];
        for (unsigned k = 0; k < 32; ++k) sum += static_cast<uint32_t>(a[row][k] * b[col][k]);
        lanes[lane]->out[j] = sum;
      }
    }
  }
}

template <bool SignedA, bool SignedB, bool Sat = false>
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
      if constexpr (Sat) {
        // Ada (sm_89) saturates in two sequential K/2 passes (2 x K=32 for m16n8k64).
        int64_t acc = static_cast<int32_t>(lanes[lane]->in[6 + j]);
        for (unsigned p = 0; p < 2; ++p) {
          for (unsigned k = 0; k < 32; ++k) acc += static_cast<int64_t>(a[row][p * 32 + k]) * static_cast<int64_t>(b[col][p * 32 + k]);
          if (acc > INT32_MAX) acc = INT32_MAX;
          if (acc < INT32_MIN) acc = INT32_MIN;
        }
        lanes[lane]->out[j] = static_cast<uint32_t>(static_cast<int32_t>(acc));
      } else {
        uint32_t sum = lanes[lane]->in[6 + j];
        for (unsigned k = 0; k < 64; ++k) sum += static_cast<uint32_t>(a[row][k] * b[col][k]);
        lanes[lane]->out[j] = sum;
      }
    }
  }
}

// mma.sp.sync.aligned.m16n8k64.row.col.s32.s8.s8.s32 with selector 0x0.
inline void sp_s8_k64_warp(Lane* const lanes[32]) {
  int a[16][64] = {}, b[8][64] = {};
  for (unsigned lane = 0; lane < 32; ++lane) {
    const uint32_t* in = lanes[lane]->in;
    const unsigned g = lane / 4, t = lane % 4;
    for (unsigned h = 0; h < 2; ++h) {
      for (unsigned rr = 0; rr < 2; ++rr) {
        const unsigned row = g + 8 * rr;
        const uint32_t meta = lanes[g * 4 + 2 * h + rr]->in[12];
        const uint32_t w = in[2 * h + rr];
        for (unsigned p = 0; p < 2; ++p) {
          const unsigned sel = (meta >> (8 * t + 4 * p)) & 0xFu;
          const unsigned i0 = sel & 3u, i1 = (sel >> 2) & 3u;
          const unsigned base_k = 32 * h + 8 * t + 4 * p;
          a[row][base_k + i0] = byte(w, 2 * p, true);
          a[row][base_k + i1] = byte(w, 2 * p + 1, true);
        }
      }
    }
    for (unsigned reg = 0; reg < 4; ++reg) {
      const uint32_t w = in[4 + reg];
      for (unsigned j = 0; j < 4; ++j) b[g][16 * reg + 4 * t + j] = byte(w, j, true);
    }
  }
  for (unsigned lane = 0; lane < 32; ++lane) {
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned row = lane / 4 + 8 * (j / 2);
      const unsigned col = 2 * (lane % 4) + j % 2;
      uint32_t sum = lanes[lane]->in[8 + j];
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
inline void s8s8_sat(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  detail::run(detail::k32_warp<true, true, true>, d, a, b, c, "mma_int::s8s8_sat outside a running fiber");
}
inline void u8s8_sat(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  detail::run(detail::k32_warp<false, true, true>, d, a, b, c, "mma_int::u8s8_sat outside a running fiber");
}
inline void s8u8_sat(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  detail::run(detail::k32_warp<true, false, true>, d, a, b, c, "mma_int::s8u8_sat outside a running fiber");
}
inline void u8u8_sat(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  detail::run(detail::k32_warp<false, false, true>, d, a, b, c, "mma_int::u8u8_sat outside a running fiber");
}
inline void s4s4_sat(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  detail::run(detail::k64_warp<true, true, true>, d, a, b, c, "mma_int::s4s4_sat outside a running fiber");
}
inline void u4s4_sat(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  detail::run(detail::k64_warp<false, true, true>, d, a, b, c, "mma_int::u4s4_sat outside a running fiber");
}
inline void s4u4_sat(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  detail::run(detail::k64_warp<true, false, true>, d, a, b, c, "mma_int::s4u4_sat outside a running fiber");
}
inline void u4u4_sat(int d[4], const uint32_t a[4], const uint32_t b[2], const int c[4]) {
  detail::run(detail::k64_warp<false, false, true>, d, a, b, c, "mma_int::u4u4_sat outside a running fiber");
}
inline void sp_s8_k64(int d[4], const uint32_t a[4], const uint32_t b[4], const int c[4], uint32_t meta) {
  static_assert(sizeof(int) == 4 && ~0 == -1, "s32 requires 32-bit two's complement int");
  if (!B.cur) stop("mma_int::sp_s8_k64 outside a running fiber");
  if (!detail::valid(d) || !detail::valid(a) || !detail::valid(b) || !detail::valid(c))
    stop("mma_int needs aligned nonnull fragments");
  uint32_t in[13];
  memcpy(in, a, 16);
  memcpy(in + 4, b, 16);
  memcpy(in + 8, c, 16);
  in[12] = meta;
  memcpy(d, warp_op(detail::sp_s8_k64_warp, in, 13).out, 16);
}

}  // namespace emu::mma_int

#endif
