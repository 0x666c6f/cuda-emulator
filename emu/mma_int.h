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

inline uint32_t check_psel(Lane* const lanes[32], uint32_t idx, uint32_t max_psel) {
  const uint32_t psel = lanes[0]->in[idx];
  if (psel > max_psel) stop("mma_int: invalid sparsity selector");
  for (unsigned lane = 1; lane < 32; ++lane)
    if (lanes[lane]->in[idx] != psel) stop("mma_int: invalid sparsity selector");
  return psel;
}

inline void check_2of4_distinct(uint32_t sel) {
  if ((sel & 3u) == ((sel >> 2) & 3u)) stop("mma_int: invalid 2:4 sparse metadata");
}

template <bool SignedA, bool SignedB, bool Sat = false>
inline void sp_k64_warp(Lane* const lanes[32]) {
  (void)check_psel(lanes, 13, 0u);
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
          check_2of4_distinct(sel);
          const unsigned base_k = 32 * h + 8 * t + 4 * p;
          a[row][base_k + (sel & 3u)] = byte(w, 2 * p, SignedA);
          a[row][base_k + ((sel >> 2) & 3u)] = byte(w, 2 * p + 1, SignedA);
        }
      }
    }
    for (unsigned reg = 0; reg < 4; ++reg) {
      const uint32_t w = in[4 + reg];
      for (unsigned j = 0; j < 4; ++j) b[g][16 * reg + 4 * t + j] = byte(w, j, SignedB);
    }
  }
  for (unsigned lane = 0; lane < 32; ++lane) {
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned row = lane / 4 + 8 * (j / 2);
      const unsigned col = 2 * (lane % 4) + j % 2;
      if (Sat) {
        int64_t acc = static_cast<int32_t>(lanes[lane]->in[8 + j]);
        for (unsigned p = 0; p < 2; ++p) {
          for (unsigned k = 0; k < 32; ++k) acc += static_cast<int64_t>(a[row][p * 32 + k]) * static_cast<int64_t>(b[col][p * 32 + k]);
          if (acc > INT32_MAX) acc = INT32_MAX;
          if (acc < INT32_MIN) acc = INT32_MIN;
        }
        lanes[lane]->out[j] = static_cast<uint32_t>(static_cast<int32_t>(acc));
      } else {
        uint32_t sum = lanes[lane]->in[8 + j];
        for (unsigned k = 0; k < 64; ++k) sum += static_cast<uint32_t>(a[row][k] * b[col][k]);
        lanes[lane]->out[j] = sum;
      }
    }
  }
}

// 2:4 byte-pair structured sparse m16n8k128.s4/u4 (two K=64 passes when Sat is true on sm_89).
template <bool SignedA, bool SignedB, bool Sat = false>
inline void sp_s4_k128_warp(Lane* const lanes[32]) {
  (void)check_psel(lanes, 13, 0u);
  int a[16][128] = {}, b[8][128] = {};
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
          check_2of4_distinct(sel);
          const unsigned i0 = sel & 3u, i1 = (sel >> 2) & 3u;
          const unsigned base_k = 64 * h + 16 * t + 8 * p;
          for (unsigned sub = 0; sub < 2; ++sub) {
            a[row][base_k + 2 * i0 + sub] = nibble(w, 4 * p + sub, SignedA);
            a[row][base_k + 2 * i1 + sub] = nibble(w, 4 * p + 2 + sub, SignedA);
          }
        }
      }
    }
    for (unsigned reg = 0; reg < 4; ++reg) {
      const uint32_t w = in[4 + reg];
      for (unsigned j = 0; j < 8; ++j) b[g][32 * reg + 8 * t + j] = nibble(w, j, SignedB);
    }
  }
  for (unsigned lane = 0; lane < 32; ++lane) {
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned row = lane / 4 + 8 * (j / 2);
      const unsigned col = 2 * (lane % 4) + j % 2;
      if (Sat) {
        int64_t acc = static_cast<int32_t>(lanes[lane]->in[8 + j]);
        for (unsigned p = 0; p < 2; ++p) {
          for (unsigned k = 0; k < 64; ++k) acc += static_cast<int64_t>(a[row][p * 64 + k]) * static_cast<int64_t>(b[col][p * 64 + k]);
          if (acc > INT32_MAX) acc = INT32_MAX;
          if (acc < INT32_MIN) acc = INT32_MIN;
        }
        lanes[lane]->out[j] = static_cast<uint32_t>(static_cast<int32_t>(acc));
      } else {
        uint32_t sum = lanes[lane]->in[8 + j];
        for (unsigned k = 0; k < 128; ++k) sum += static_cast<uint32_t>(a[row][k] * b[col][k]);
        lanes[lane]->out[j] = sum;
      }
    }
  }
}

template <int Bits, bool SignedA, bool SignedB, bool Sat = false>
inline void sp_short_warp(Lane* const lanes[32]) {
  const uint32_t psel = check_psel(lanes, 9, 1u);
  constexpr unsigned K = Bits == 4 ? 64u : 32u;
  constexpr unsigned EPW = 32u / Bits;
  int a[16][K] = {}, b[8][K] = {};
  for (unsigned lane = 0; lane < 32; ++lane) {
    const uint32_t* in = lanes[lane]->in;
    const unsigned g = lane / 4, t = lane % 4;
    for (unsigned rr = 0; rr < 2; ++rr) {
      const uint32_t meta = lanes[g * 4 + 2u * psel + rr]->in[8];
      const uint32_t w = in[rr];
      for (unsigned p = 0; p < 2; ++p) {
        const unsigned sel = (meta >> (8 * t + 4 * p)) & 0xFu;
        check_2of4_distinct(sel);
        const unsigned i0 = sel & 3u, i1 = (sel >> 2) & 3u;
        if (Bits == 8) {
          const unsigned bk = 8 * t + 4 * p;
          a[g + 8 * rr][bk + i0] = byte(w, 2 * p, SignedA);
          a[g + 8 * rr][bk + i1] = byte(w, 2 * p + 1, SignedA);
        } else {
          const unsigned bk = 16 * t + 8 * p;
          for (unsigned sub = 0; sub < 2; ++sub) {
            a[g + 8 * rr][bk + 2 * i0 + sub] = nibble(w, 4 * p + sub, SignedA);
            a[g + 8 * rr][bk + 2 * i1 + sub] = nibble(w, 4 * p + 2 + sub, SignedA);
          }
        }
      }
    }
    for (unsigned reg = 0; reg < 2; ++reg) {
      const uint32_t w = in[2 + reg];
      for (unsigned j = 0; j < EPW; ++j)
        b[g][4 * EPW * reg + EPW * t + j] = Bits == 8 ? byte(w, j, SignedB) : nibble(w, j, SignedB);
    }
  }
  for (unsigned lane = 0; lane < 32; ++lane) {
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned row = lane / 4 + 8 * (j / 2);
      const unsigned col = 2 * (lane % 4) + j % 2;
      if (Sat) {
        int64_t acc = static_cast<int32_t>(lanes[lane]->in[4 + j]);
        for (unsigned k = 0; k < K; ++k) acc += static_cast<int64_t>(a[row][k]) * static_cast<int64_t>(b[col][k]);
        if (acc > INT32_MAX) acc = INT32_MAX;
        if (acc < INT32_MIN) acc = INT32_MIN;
        lanes[lane]->out[j] = static_cast<uint32_t>(static_cast<int32_t>(acc));
      } else {
        uint32_t sum = lanes[lane]->in[4 + j];
        for (unsigned k = 0; k < K; ++k) sum += static_cast<uint32_t>(a[row][k] * b[col][k]);
        lanes[lane]->out[j] = sum;
      }
    }
  }
}

template <int M, int Bits, bool SignedA, bool SignedB, bool Sat = false>
inline void dense_short_warp(Lane* const lanes[32]) {
  constexpr unsigned K = Bits == 4 ? 32u : 16u;
  constexpr unsigned EPW = 32u / Bits;
  constexpr unsigned NC = M == 16 ? 4u : 2u;
  constexpr unsigned AOFF = M == 16 ? 2u : 1u;
  int a[M][K], b[8][K];
  for (unsigned lane = 0; lane < 32; ++lane) {
    const uint32_t* in = lanes[lane]->in;
    const unsigned g = lane / 4, t = lane % 4;
    for (unsigned j = 0; j < EPW; ++j) {
      a[g][EPW * t + j] = Bits == 8 ? byte(in[0], j, SignedA) : nibble(in[0], j, SignedA);
      if (M == 16) a[g + 8][EPW * t + j] = Bits == 8 ? byte(in[1], j, SignedA) : nibble(in[1], j, SignedA);
      b[g][EPW * t + j] = Bits == 8 ? byte(in[AOFF], j, SignedB) : nibble(in[AOFF], j, SignedB);
    }
  }
  for (unsigned lane = 0; lane < 32; ++lane) {
    for (unsigned j = 0; j < NC; ++j) {
      const unsigned row = lane / 4 + 8 * (j / 2);
      const unsigned col = 2 * (lane % 4) + j % 2;
      if (Sat) {
        int64_t acc = static_cast<int32_t>(lanes[lane]->in[AOFF + 1u + j]);
        for (unsigned k = 0; k < K; ++k) acc += static_cast<int64_t>(a[row][k]) * static_cast<int64_t>(b[col][k]);
        if (acc > INT32_MAX) acc = INT32_MAX;
        if (acc < INT32_MIN) acc = INT32_MIN;
        lanes[lane]->out[j] = static_cast<uint32_t>(static_cast<int32_t>(acc));
      } else {
        uint32_t sum = lanes[lane]->in[AOFF + 1u + j];
        for (unsigned k = 0; k < K; ++k) sum += static_cast<uint32_t>(a[row][k] * b[col][k]);
        lanes[lane]->out[j] = sum;
      }
    }
  }
}

template <bool AndOp>
inline void m8_b1_warp(Lane* const lanes[32]) {
  uint32_t a[8][4], b[8][4];
  for (unsigned lane = 0; lane < 32; ++lane) {
    const unsigned g = lane / 4, t = lane % 4;
    a[g][t] = lanes[lane]->in[0];
    b[g][t] = lanes[lane]->in[1];
  }
  for (unsigned lane = 0; lane < 32; ++lane) {
    for (unsigned j = 0; j < 2; ++j) {
      const unsigned row = lane / 4, col = 2 * (lane % 4) + j;
      uint32_t sum = lanes[lane]->in[2 + j];
      for (unsigned k = 0; k < 4; ++k)
        sum += static_cast<uint32_t>(__builtin_popcount(AndOp ? (a[row][k] & b[col][k]) : (a[row][k] ^ b[col][k])));
      lanes[lane]->out[j] = sum;
    }
  }
}

template <bool AndOp>
inline void k128_b1_warp(Lane* const lanes[32]) {
  uint32_t a[16][4], b[8][4];
  for (unsigned lane = 0; lane < 32; ++lane) {
    const unsigned g = lane / 4, t = lane % 4;
    a[g][t] = lanes[lane]->in[0];
    a[g + 8][t] = lanes[lane]->in[1];
    b[g][t] = lanes[lane]->in[2];
  }
  for (unsigned lane = 0; lane < 32; ++lane) {
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned row = lane / 4 + 8 * (j / 2), col = 2 * (lane % 4) + j % 2;
      uint32_t sum = lanes[lane]->in[3 + j];
      for (unsigned k = 0; k < 4; ++k)
        sum += static_cast<uint32_t>(__builtin_popcount(AndOp ? (a[row][k] & b[col][k]) : (a[row][k] ^ b[col][k])));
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
  if (!B.cur || B.cur->state != RUN) stop(name);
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
inline void run_sp(WarpFn fn, int d[4], const uint32_t a[4], const uint32_t b[4], const int c[4], uint32_t meta, uint32_t psel, const char* name) {
  static_assert(sizeof(int) == 4 && ~0 == -1, "s32 requires 32-bit two's complement int");
  if (!B.cur || B.cur->state != RUN) stop(name);
  if (!detail::valid(d) || !detail::valid(a) || !detail::valid(b) || !detail::valid(c))
    stop("mma_int needs aligned nonnull fragments");
  uint32_t in[14];
  memcpy(in, a, 16); memcpy(in + 4, b, 16); memcpy(in + 8, c, 16);
  in[12] = meta; in[13] = psel;
  memcpy(d, warp_op(fn, in, 14).out, 16);
}

inline void run_sp_short(WarpFn fn, int d[4], const uint32_t a[2], const uint32_t b[2], const int c[4], uint32_t meta, uint32_t psel, const char* name) {
  static_assert(sizeof(int) == 4 && ~0 == -1, "s32 requires 32-bit two's complement int");
  if (!B.cur || B.cur->state != RUN) stop(name);
  if (!detail::valid(d) || !detail::valid(a) || !detail::valid(b) || !detail::valid(c))
    stop("mma_int needs aligned nonnull fragments");
  uint32_t in[10];
  memcpy(in, a, 8); memcpy(in + 2, b, 8); memcpy(in + 4, c, 16);
  in[8] = meta; in[9] = psel;
  memcpy(d, warp_op(fn, in, 10).out, 16);
}

inline void run_k16_32(WarpFn fn, int d[4], const uint32_t a[2], uint32_t b0, const int c[4], const char* name) {
  static_assert(sizeof(int) == 4 && ~0 == -1, "s32 requires 32-bit two's complement int");
  if (!B.cur || B.cur->state != RUN) stop(name);
  if (!detail::valid(d) || !detail::valid(a) || !detail::valid(c)) stop("mma_int needs aligned nonnull fragments");
  uint32_t in[7];
  memcpy(in, a, 8); in[2] = b0; memcpy(in + 3, c, 16);
  memcpy(d, warp_op(fn, in, 7).out, 16);
}

inline void run_m8(WarpFn fn, int d[2], uint32_t a0, uint32_t b0, const int c[2], const char* name) {
  static_assert(sizeof(int) == 4 && ~0 == -1, "s32 requires 32-bit two's complement int");
  if (!B.cur || B.cur->state != RUN) stop(name);
  if (!detail::valid(d) || !detail::valid(c)) stop("mma_int needs aligned nonnull fragments");
  uint32_t in[4];
  in[0] = a0; in[1] = b0; memcpy(in + 2, c, 8);
  memcpy(d, warp_op(fn, in, 4).out, 8);
}

inline void sp_s8_k64(int d[4], const uint32_t a[4], const uint32_t b[4], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp(detail::sp_k64_warp<true, true, false>, d, a, b, c, meta, psel, "mma_int::sp_s8_k64 outside a running fiber");
}
inline void sp_u8s8_k64(int d[4], const uint32_t a[4], const uint32_t b[4], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp(detail::sp_k64_warp<false, true, false>, d, a, b, c, meta, psel, "mma_int::sp_u8s8_k64 outside a running fiber");
}
inline void sp_s8u8_k64(int d[4], const uint32_t a[4], const uint32_t b[4], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp(detail::sp_k64_warp<true, false, false>, d, a, b, c, meta, psel, "mma_int::sp_s8u8_k64 outside a running fiber");
}
inline void sp_u8u8_k64(int d[4], const uint32_t a[4], const uint32_t b[4], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp(detail::sp_k64_warp<false, false, false>, d, a, b, c, meta, psel, "mma_int::sp_u8u8_k64 outside a running fiber");
}
inline void sp_s8s8_sat_k64(int d[4], const uint32_t a[4], const uint32_t b[4], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp(detail::sp_k64_warp<true, true, true>, d, a, b, c, meta, psel, "mma_int::sp_s8s8_sat_k64 outside a running fiber");
}
inline void sp_u8s8_sat_k64(int d[4], const uint32_t a[4], const uint32_t b[4], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp(detail::sp_k64_warp<false, true, true>, d, a, b, c, meta, psel, "mma_int::sp_u8s8_sat_k64 outside a running fiber");
}
inline void sp_s8u8_sat_k64(int d[4], const uint32_t a[4], const uint32_t b[4], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp(detail::sp_k64_warp<true, false, true>, d, a, b, c, meta, psel, "mma_int::sp_s8u8_sat_k64 outside a running fiber");
}
inline void sp_u8u8_sat_k64(int d[4], const uint32_t a[4], const uint32_t b[4], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp(detail::sp_k64_warp<false, false, true>, d, a, b, c, meta, psel, "mma_int::sp_u8u8_sat_k64 outside a running fiber");
}
inline void sp_s4s4_k128(int d[4], const uint32_t a[4], const uint32_t b[4], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp(detail::sp_s4_k128_warp<true, true, false>, d, a, b, c, meta, psel, "mma_int::sp_s4s4_k128 outside a running fiber");
}
inline void sp_u4s4_k128(int d[4], const uint32_t a[4], const uint32_t b[4], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp(detail::sp_s4_k128_warp<false, true, false>, d, a, b, c, meta, psel, "mma_int::sp_u4s4_k128 outside a running fiber");
}
inline void sp_s4u4_k128(int d[4], const uint32_t a[4], const uint32_t b[4], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp(detail::sp_s4_k128_warp<true, false, false>, d, a, b, c, meta, psel, "mma_int::sp_s4u4_k128 outside a running fiber");
}
inline void sp_u4u4_k128(int d[4], const uint32_t a[4], const uint32_t b[4], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp(detail::sp_s4_k128_warp<false, false, false>, d, a, b, c, meta, psel, "mma_int::sp_u4u4_k128 outside a running fiber");
}
inline void sp_s4s4_sat_k128(int d[4], const uint32_t a[4], const uint32_t b[4], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp(detail::sp_s4_k128_warp<true, true, true>, d, a, b, c, meta, psel, "mma_int::sp_s4s4_sat_k128 outside a running fiber");
}
inline void sp_u4s4_sat_k128(int d[4], const uint32_t a[4], const uint32_t b[4], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp(detail::sp_s4_k128_warp<false, true, true>, d, a, b, c, meta, psel, "mma_int::sp_u4s4_sat_k128 outside a running fiber");
}
inline void sp_s4u4_sat_k128(int d[4], const uint32_t a[4], const uint32_t b[4], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp(detail::sp_s4_k128_warp<true, false, true>, d, a, b, c, meta, psel, "mma_int::sp_s4u4_sat_k128 outside a running fiber");
}
inline void sp_u4u4_sat_k128(int d[4], const uint32_t a[4], const uint32_t b[4], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp(detail::sp_s4_k128_warp<false, false, true>, d, a, b, c, meta, psel, "mma_int::sp_u4u4_sat_k128 outside a running fiber");
}
inline void sp_s8_k32(int d[4], const uint32_t a[2], const uint32_t b[2], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp_short(detail::sp_short_warp<8, true, true, false>, d, a, b, c, meta, psel, "mma_int::sp_s8_k32 outside a running fiber");
}
inline void sp_s8_sat_k32(int d[4], const uint32_t a[2], const uint32_t b[2], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp_short(detail::sp_short_warp<8, true, true, true>, d, a, b, c, meta, psel, "mma_int::sp_s8_sat_k32 outside a running fiber");
}
inline void sp_s4_k64(int d[4], const uint32_t a[2], const uint32_t b[2], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp_short(detail::sp_short_warp<4, true, true, false>, d, a, b, c, meta, psel, "mma_int::sp_s4_k64 outside a running fiber");
}
inline void sp_s4_sat_k64(int d[4], const uint32_t a[2], const uint32_t b[2], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp_short(detail::sp_short_warp<4, true, true, true>, d, a, b, c, meta, psel, "mma_int::sp_s4_sat_k64 outside a running fiber");
}
inline void sp_u8s8_k32(int d[4], const uint32_t a[2], const uint32_t b[2], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp_short(detail::sp_short_warp<8, false, true, false>, d, a, b, c, meta, psel, "mma_int::sp_u8s8_k32 outside a running fiber");
}
inline void sp_s8u8_k32(int d[4], const uint32_t a[2], const uint32_t b[2], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp_short(detail::sp_short_warp<8, true, false, false>, d, a, b, c, meta, psel, "mma_int::sp_s8u8_k32 outside a running fiber");
}
inline void sp_u8u8_k32(int d[4], const uint32_t a[2], const uint32_t b[2], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp_short(detail::sp_short_warp<8, false, false, false>, d, a, b, c, meta, psel, "mma_int::sp_u8u8_k32 outside a running fiber");
}
inline void sp_u8s8_sat_k32(int d[4], const uint32_t a[2], const uint32_t b[2], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp_short(detail::sp_short_warp<8, false, true, true>, d, a, b, c, meta, psel, "mma_int::sp_u8s8_sat_k32 outside a running fiber");
}
inline void sp_s8u8_sat_k32(int d[4], const uint32_t a[2], const uint32_t b[2], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp_short(detail::sp_short_warp<8, true, false, true>, d, a, b, c, meta, psel, "mma_int::sp_s8u8_sat_k32 outside a running fiber");
}
inline void sp_u8u8_sat_k32(int d[4], const uint32_t a[2], const uint32_t b[2], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp_short(detail::sp_short_warp<8, false, false, true>, d, a, b, c, meta, psel, "mma_int::sp_u8u8_sat_k32 outside a running fiber");
}
inline void sp_u4s4_k64(int d[4], const uint32_t a[2], const uint32_t b[2], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp_short(detail::sp_short_warp<4, false, true, false>, d, a, b, c, meta, psel, "mma_int::sp_u4s4_k64 outside a running fiber");
}
inline void sp_s4u4_k64(int d[4], const uint32_t a[2], const uint32_t b[2], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp_short(detail::sp_short_warp<4, true, false, false>, d, a, b, c, meta, psel, "mma_int::sp_s4u4_k64 outside a running fiber");
}
inline void sp_u4u4_k64(int d[4], const uint32_t a[2], const uint32_t b[2], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp_short(detail::sp_short_warp<4, false, false, false>, d, a, b, c, meta, psel, "mma_int::sp_u4u4_k64 outside a running fiber");
}
inline void sp_u4s4_sat_k64(int d[4], const uint32_t a[2], const uint32_t b[2], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp_short(detail::sp_short_warp<4, false, true, true>, d, a, b, c, meta, psel, "mma_int::sp_u4s4_sat_k64 outside a running fiber");
}
inline void sp_s4u4_sat_k64(int d[4], const uint32_t a[2], const uint32_t b[2], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp_short(detail::sp_short_warp<4, true, false, true>, d, a, b, c, meta, psel, "mma_int::sp_s4u4_sat_k64 outside a running fiber");
}
inline void sp_u4u4_sat_k64(int d[4], const uint32_t a[2], const uint32_t b[2], const int c[4], uint32_t meta, uint32_t psel = 0) {
  run_sp_short(detail::sp_short_warp<4, false, false, true>, d, a, b, c, meta, psel, "mma_int::sp_u4u4_sat_k64 outside a running fiber");
}
inline void k16_s8s8(int d[4], const uint32_t a[2], uint32_t b0, const int c[4]) {
  run_k16_32(detail::dense_short_warp<16, 8, true, true, false>, d, a, b0, c, "mma_int::k16_s8s8 outside a running fiber");
}
inline void k16_u8s8(int d[4], const uint32_t a[2], uint32_t b0, const int c[4]) {
  run_k16_32(detail::dense_short_warp<16, 8, false, true, false>, d, a, b0, c, "mma_int::k16_u8s8 outside a running fiber");
}
inline void k16_s8u8(int d[4], const uint32_t a[2], uint32_t b0, const int c[4]) {
  run_k16_32(detail::dense_short_warp<16, 8, true, false, false>, d, a, b0, c, "mma_int::k16_s8u8 outside a running fiber");
}
inline void k16_u8u8(int d[4], const uint32_t a[2], uint32_t b0, const int c[4]) {
  run_k16_32(detail::dense_short_warp<16, 8, false, false, false>, d, a, b0, c, "mma_int::k16_u8u8 outside a running fiber");
}
inline void k16_s8s8_sat(int d[4], const uint32_t a[2], uint32_t b0, const int c[4]) {
  run_k16_32(detail::dense_short_warp<16, 8, true, true, true>, d, a, b0, c, "mma_int::k16_s8s8_sat outside a running fiber");
}
inline void k16_u8u8_sat(int d[4], const uint32_t a[2], uint32_t b0, const int c[4]) {
  run_k16_32(detail::dense_short_warp<16, 8, false, false, true>, d, a, b0, c, "mma_int::k16_u8u8_sat outside a running fiber");
}
inline void k16_u8s8_sat(int d[4], const uint32_t a[2], uint32_t b0, const int c[4]) {
  run_k16_32(detail::dense_short_warp<16, 8, false, true, true>, d, a, b0, c, "mma_int::k16_u8s8_sat outside a running fiber");
}
inline void k16_s8u8_sat(int d[4], const uint32_t a[2], uint32_t b0, const int c[4]) {
  run_k16_32(detail::dense_short_warp<16, 8, true, false, true>, d, a, b0, c, "mma_int::k16_s8u8_sat outside a running fiber");
}
inline void k32_s4s4(int d[4], const uint32_t a[2], uint32_t b0, const int c[4]) {
  run_k16_32(detail::dense_short_warp<16, 4, true, true, false>, d, a, b0, c, "mma_int::k32_s4s4 outside a running fiber");
}
inline void k32_u4s4(int d[4], const uint32_t a[2], uint32_t b0, const int c[4]) {
  run_k16_32(detail::dense_short_warp<16, 4, false, true, false>, d, a, b0, c, "mma_int::k32_u4s4 outside a running fiber");
}
inline void k32_s4u4(int d[4], const uint32_t a[2], uint32_t b0, const int c[4]) {
  run_k16_32(detail::dense_short_warp<16, 4, true, false, false>, d, a, b0, c, "mma_int::k32_s4u4 outside a running fiber");
}
inline void k32_u4u4(int d[4], const uint32_t a[2], uint32_t b0, const int c[4]) {
  run_k16_32(detail::dense_short_warp<16, 4, false, false, false>, d, a, b0, c, "mma_int::k32_u4u4 outside a running fiber");
}
inline void k32_s4s4_sat(int d[4], const uint32_t a[2], uint32_t b0, const int c[4]) {
  run_k16_32(detail::dense_short_warp<16, 4, true, true, true>, d, a, b0, c, "mma_int::k32_s4s4_sat outside a running fiber");
}
inline void k32_u4u4_sat(int d[4], const uint32_t a[2], uint32_t b0, const int c[4]) {
  run_k16_32(detail::dense_short_warp<16, 4, false, false, true>, d, a, b0, c, "mma_int::k32_u4u4_sat outside a running fiber");
}
inline void k32_u4s4_sat(int d[4], const uint32_t a[2], uint32_t b0, const int c[4]) {
  run_k16_32(detail::dense_short_warp<16, 4, false, true, true>, d, a, b0, c, "mma_int::k32_u4s4_sat outside a running fiber");
}
inline void k32_s4u4_sat(int d[4], const uint32_t a[2], uint32_t b0, const int c[4]) {
  run_k16_32(detail::dense_short_warp<16, 4, true, false, true>, d, a, b0, c, "mma_int::k32_s4u4_sat outside a running fiber");
}
inline void m8_k16_s8s8(int d[2], uint32_t a0, uint32_t b0, const int c[2]) {
  run_m8(detail::dense_short_warp<8, 8, true, true, false>, d, a0, b0, c, "mma_int::m8_k16_s8s8 outside a running fiber");
}
inline void m8_k16_u8s8(int d[2], uint32_t a0, uint32_t b0, const int c[2]) {
  run_m8(detail::dense_short_warp<8, 8, false, true, false>, d, a0, b0, c, "mma_int::m8_k16_u8s8 outside a running fiber");
}
inline void m8_k16_s8u8(int d[2], uint32_t a0, uint32_t b0, const int c[2]) {
  run_m8(detail::dense_short_warp<8, 8, true, false, false>, d, a0, b0, c, "mma_int::m8_k16_s8u8 outside a running fiber");
}
inline void m8_k16_u8u8(int d[2], uint32_t a0, uint32_t b0, const int c[2]) {
  run_m8(detail::dense_short_warp<8, 8, false, false, false>, d, a0, b0, c, "mma_int::m8_k16_u8u8 outside a running fiber");
}
inline void m8_k16_s8s8_sat(int d[2], uint32_t a0, uint32_t b0, const int c[2]) {
  run_m8(detail::dense_short_warp<8, 8, true, true, true>, d, a0, b0, c, "mma_int::m8_k16_s8s8_sat outside a running fiber");
}
inline void m8_k16_u8s8_sat(int d[2], uint32_t a0, uint32_t b0, const int c[2]) {
  run_m8(detail::dense_short_warp<8, 8, false, true, true>, d, a0, b0, c, "mma_int::m8_k16_u8s8_sat outside a running fiber");
}
inline void m8_k16_s8u8_sat(int d[2], uint32_t a0, uint32_t b0, const int c[2]) {
  run_m8(detail::dense_short_warp<8, 8, true, false, true>, d, a0, b0, c, "mma_int::m8_k16_s8u8_sat outside a running fiber");
}
inline void m8_k16_u8u8_sat(int d[2], uint32_t a0, uint32_t b0, const int c[2]) {
  run_m8(detail::dense_short_warp<8, 8, false, false, true>, d, a0, b0, c, "mma_int::m8_k16_u8u8_sat outside a running fiber");
}
inline void m8_k32_s4s4(int d[2], uint32_t a0, uint32_t b0, const int c[2]) {
  run_m8(detail::dense_short_warp<8, 4, true, true, false>, d, a0, b0, c, "mma_int::m8_k32_s4s4 outside a running fiber");
}
inline void m8_k32_u4s4(int d[2], uint32_t a0, uint32_t b0, const int c[2]) {
  run_m8(detail::dense_short_warp<8, 4, false, true, false>, d, a0, b0, c, "mma_int::m8_k32_u4s4 outside a running fiber");
}
inline void m8_k32_s4u4(int d[2], uint32_t a0, uint32_t b0, const int c[2]) {
  run_m8(detail::dense_short_warp<8, 4, true, false, false>, d, a0, b0, c, "mma_int::m8_k32_s4u4 outside a running fiber");
}
inline void m8_k32_u4u4(int d[2], uint32_t a0, uint32_t b0, const int c[2]) {
  run_m8(detail::dense_short_warp<8, 4, false, false, false>, d, a0, b0, c, "mma_int::m8_k32_u4u4 outside a running fiber");
}
inline void m8_k32_s4s4_sat(int d[2], uint32_t a0, uint32_t b0, const int c[2]) {
  run_m8(detail::dense_short_warp<8, 4, true, true, true>, d, a0, b0, c, "mma_int::m8_k32_s4s4_sat outside a running fiber");
}
inline void m8_k32_u4s4_sat(int d[2], uint32_t a0, uint32_t b0, const int c[2]) {
  run_m8(detail::dense_short_warp<8, 4, false, true, true>, d, a0, b0, c, "mma_int::m8_k32_u4s4_sat outside a running fiber");
}
inline void m8_k32_s4u4_sat(int d[2], uint32_t a0, uint32_t b0, const int c[2]) {
  run_m8(detail::dense_short_warp<8, 4, true, false, true>, d, a0, b0, c, "mma_int::m8_k32_s4u4_sat outside a running fiber");
}
inline void m8_k32_u4u4_sat(int d[2], uint32_t a0, uint32_t b0, const int c[2]) {
  run_m8(detail::dense_short_warp<8, 4, false, false, true>, d, a0, b0, c, "mma_int::m8_k32_u4u4_sat outside a running fiber");
}
inline void m8_b1_xor(int d[2], uint32_t a0, uint32_t b0, const int c[2]) {
  run_m8(detail::m8_b1_warp<false>, d, a0, b0, c, "mma_int::m8_b1_xor outside a running fiber");
}
inline void m8_b1_and(int d[2], uint32_t a0, uint32_t b0, const int c[2]) {
  run_m8(detail::m8_b1_warp<true>, d, a0, b0, c, "mma_int::m8_b1_and outside a running fiber");
}
inline void k128_b1_xor(int d[4], const uint32_t a[2], uint32_t b0, const int c[4]) {
  run_k16_32(detail::k128_b1_warp<false>, d, a, b0, c, "mma_int::k128_b1_xor outside a running fiber");
}
inline void k128_b1_and(int d[4], const uint32_t a[2], uint32_t b0, const int c[4]) {
  run_k16_32(detail::k128_b1_warp<true>, d, a, b0, c, "mma_int::k128_b1_and outside a running fiber");
}

}  // namespace emu::mma_int

#endif
