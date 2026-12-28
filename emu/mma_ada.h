/* mma_ada.h: the FP16, BF16 and E4M3 MMAs of an Ada Lovelace GPU (sm_89, RTX 4060 Ti), using tensor_sum.h.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Opt in by including it; outside API 1. All 32 lanes of a warp call, each with its own fragments.
 *
 *   fp16      mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32       (2 x K=8, kFrac=24, RTZ/RTZ, unnormalized product exp)
 *   bf16      mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32     (2 x K=8, kFrac=24, RTZ/RTZ, unnormalized product exp)
 *   tf32      mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32      (2 x K=4, kFrac=24, RTZ/RTZ, truncates input bits 0..12)
 *   e4m3      mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32     (2 x K=16, kFrac=13, 14-bit RTZ output)
 *   e5m2 / mixed FP8 (f32 acc): same 2 x K=16, kFrac=13, 14-bit RTZ rule
 *   f16_acc   m16n8k16.f16.f16.f16.f16                                (2 x K=8, kFrac=24, RNE to FP16)
 *   fp8_f16   m16n8k32.f16.{e4m3,e5m2}.{e4m3,e5m2}.f16                (2 x K=16, kFrac=13, RNE to FP16, Inf propagates across passes)
 *   sp_f16_k32 / sp_e4m3_k64: 2:4 sparse MMA (psel=0x0)
 *
 * D takes the place of C. For the form that starts from zero, pass zeros. */
#ifndef CUDA_EMU_MMA_ADA_H
#define CUDA_EMU_MMA_ADA_H

#include "cuda_emu.h"

namespace emu {
namespace mma_ada {

inline bool frag_valid(const void* p) { return p && reinterpret_cast<uintptr_t>(p) % 4 == 0; }

inline void check_args(const void* d, const void* a, const char* name) {
  if (!B.cur || B.cur->state != RUN) stop(name);
  if (!frag_valid(d) || !frag_valid(a)) stop("mma_ada needs aligned nonnull fragments");
}

inline void check_args(const void* d, const void* a, const void* b, const char* name) {
  if (!B.cur || B.cur->state != RUN) stop(name);
  if (!frag_valid(d) || !frag_valid(a) || !frag_valid(b)) stop("mma_ada needs aligned nonnull fragments");
}

template <int E, int M>
inline void k16_warp(Lane* const l[32]) {
  tensor::Factor a[16][16], b[8][16];
  for (uint32_t t = 0; t < 32; t++) {
    const uint32_t *in = l[t]->in, q = 2 * (t % 4);
    for (uint32_t e = 0; e < 8; e++)
      a[t / 4 + 8 * (e / 2 % 2)][q + e % 2 + 8 * (e / 4)] = tensor::factor<E, M>(in[4 + e / 2] >> (16 * (e % 2)) & 0xFFFFu);
    for (uint32_t e = 0; e < 4; e++)
      b[t / 4][8 * (e / 2) + q + e % 2] = tensor::factor<E, M>(in[8 + e / 2] >> (16 * (e % 2)) & 0xFFFFu);
  }
  for (uint32_t t = 0; t < 32; t++) {
    for (uint32_t e = 0; e < 4; e++) {
      const tensor::Factor *x = a[t / 4 + 8 * (e / 2)], *y = b[2 * (t % 4) + e % 2];
      float acc = bits<float>(l[t]->in[e]);
      for (int p = 0; p < 2; p++) {
        bool finite = (bits<uint32_t>(acc) & 0x7F800000u) != 0x7F800000u;
        for (int k = 0; k < 8; k++)
          finite &= x[8 * p + k].kind == tensor::Factor::finite && y[8 * p + k].kind == tensor::Factor::finite;
        acc = finite ? tensor::add<M, 8, 24, 24>(acc, x + 8 * p, y + 8 * p, 0)
                     : tensor::add_any<M, 8, 24, 24>(acc, x + 8 * p, y + 8 * p, 0);
      }
      l[t]->out[e] = bits<uint32_t>(acc);
    }
  }
}

template <int E, int M>
inline void k16(float c[4], const uint32_t a[4], const uint32_t b[2], const char* name) {
  check_args(c, a, b, name);
  uint32_t in[10];
  memcpy(in, c, 16);
  memcpy(in + 4, a, 16);
  memcpy(in + 8, b, 8);
  memcpy(c, warp_op(k16_warp<E, M>, in, 10).out, 16);
}

inline void fp16(float c[4], const uint32_t a[4], const uint32_t b[2]) { k16<5, 10>(c, a, b, "mma_ada::fp16 outside a running fiber"); }
inline void bf16(float c[4], const uint32_t a[4], const uint32_t b[2]) { k16<8, 7>(c, a, b, "mma_ada::bf16 outside a running fiber"); }

inline tensor::Factor factor_e5m2(uint32_t code) { return tensor::factor<5, 2>(code & 255u); }

inline uint32_t cvt_e5m2_rn_satfinite(float x) {
  const uint32_t u = bits<uint32_t>(x), sign = (u >> 24) & 0x80u, a = u & 0x7FFFFFFFu, e = a >> 23;
  if (a > 0x7F800000u) return 0x7Fu;
  if (a >= 0x47600000u) return sign | 0x7Bu;  // 57344 and above (incl. +/-Inf) saturate to max finite E5M2
  if (e >= 113u) {
    const uint32_t v = a - (112u << 23);
    const uint32_t q = v >> 21, rest = v & ((1u << 21) - 1u), half = 1u << 20;
    return sign | (q + (rest > half || (rest == half && (q & 1u))));
  }
  if (e < 110u) return sign;
  const uint32_t sh = 134u - e;
  const uint32_t m = (a & 0x7FFFFFu) | 0x800000u;
  const uint32_t q = m >> sh, rest = m & ((1u << sh) - 1u), half = 1u << (sh - 1u);
  return sign | (q + (rest > half || (rest == half && (q & 1u))));
}

inline uint16_t cvt_e5m2x2_rn_satfinite(float hi, float lo) {
  return static_cast<uint16_t>(cvt_e5m2_rn_satfinite(lo) | (cvt_e5m2_rn_satfinite(hi) << 8));
}

inline uint32_t e5m2x2_to_f16x2(uint16_t p) {
  auto one = [](uint32_t b) -> uint32_t {
    if ((b & 0x7Fu) > 0x7Cu) return 0x7FFFu;
    return (b << 8) & 0xFFFFu;
  };
  return one(p & 0xFFu) | (one(p >> 8) << 16);
}

template <bool A5, bool B5>
inline void fp8_f32_warp(Lane* const l[32]) {
  tensor::Factor a[16][32], b[8][32];
  for (uint32_t i = 0; i < 32; i++) {
    const uint32_t *in = l[i]->in, g = i / 4, t = i % 4;
    for (uint32_t j = 0; j < 4; j++) {
      for (uint32_t r = 0; r < 4; r++) {
        const uint32_t v = in[4 + r] >> (8 * j) & 255u;
        a[g + 8 * (r % 2)][16 * (r / 2) + 4 * t + j] = A5 ? factor_e5m2(v) : tensor::factor_e4m3(v);
      }
      for (uint32_t r = 0; r < 2; r++) {
        const uint32_t v = in[8 + r] >> (8 * j) & 255u;
        b[g][16 * r + 4 * t + j] = B5 ? factor_e5m2(v) : tensor::factor_e4m3(v);
      }
    }
  }
  constexpr int kProdM = (A5 ? 2 : 3) + (B5 ? 2 : 3);
  for (uint32_t i = 0; i < 32; i++) {
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = i / 4 + 8 * (r / 2), col = 2 * (i % 4) + r % 2;
      float acc = bits<float>(l[i]->in[r]);
      for (int p = 0; p < 2; p++) {
        const tensor::Factor* x = a[row] + 16 * p;
        const tensor::Factor* y = b[col] + 16 * p;
        bool finite = (bits<uint32_t>(acc) & 0x7F800000u) != 0x7F800000u;
        for (int k = 0; k < 16; k++)
          finite &= x[k].kind == tensor::Factor::finite && y[k].kind == tensor::Factor::finite;
        if (!finite) {
          const uint32_t from = bits<uint32_t>(acc);
          bool nan = (from & 0x7FFFFFFFu) > 0x7F800000u, inf[2] = {from == 0x7F800000u, from == 0xFF800000u};
          for (int k = 0; k < 16; k++) {
            if (x[k].kind == tensor::Factor::finite && y[k].kind == tensor::Factor::finite) continue;
            nan |= x[k].kind == tensor::Factor::nan || y[k].kind == tensor::Factor::nan || x[k].mantissa == 0 || y[k].mantissa == 0;
            inf[(x[k].mantissa < 0) != (y[k].mantissa < 0)] = true;
          }
          acc = (nan || (inf[0] && inf[1])) ? bits<float>(kNan)
                                            : (inf[0] || inf[1]) ? bits<float>(inf[0] ? 0x7F800000u : 0xFF800000u) : acc;
          continue;
        }
        const tensor::Factor from = tensor::factor<8, 23>(bits<uint32_t>(acc));
        int32_t product[16], exponent[16], top = INT32_MIN;
        for (int k = 0; k < 16; k++) {
          product[k] = x[k].mantissa * y[k].mantissa;
          exponent[k] = x[k].exponent + y[k].exponent;
          const int32_t e = product[k] ? exponent[k] : INT32_MIN;
          top = e > top ? e : top;
        }
        if (from.mantissa && from.exponent > top) top = from.exponent;
        if (top == INT32_MIN) {
          acc = 0.0f;
          continue;
        }
        int64_t sum = from.mantissa ? tensor::aligned<23, 13>(from.mantissa, from.exponent, top) : 0;
        for (int k = 0; k < 16; k++)
          sum += product[k] ? tensor::aligned<kProdM, 13>(product[k], exponent[k], top) : 0;
        acc = tensor::cut<13, 14>(sum, top);
      }
      l[i]->out[r] = bits<uint32_t>(acc);
    }
  }
}

template <bool A5, bool B5>
inline void fp8_f32(float c[4], const uint32_t a[4], const uint32_t b[2], const char* name) {
  check_args(c, a, b, name);
  uint32_t in[10];
  memcpy(in, c, 16);
  memcpy(in + 4, a, 16);
  memcpy(in + 8, b, 8);
  memcpy(c, warp_op(fp8_f32_warp<A5, B5>, in, 10).out, 16);
}

inline void e4m3(float c[4], const uint32_t a[4], const uint32_t b[2]) { fp8_f32<false, false>(c, a, b, "mma_ada::e4m3 outside a running fiber"); }
inline void e5m2(float c[4], const uint32_t a[4], const uint32_t b[2]) { fp8_f32<true, true>(c, a, b, "mma_ada::e5m2 outside a running fiber"); }
inline void e4m3_e5m2(float c[4], const uint32_t a[4], const uint32_t b[2]) { fp8_f32<false, true>(c, a, b, "mma_ada::e4m3_e5m2 outside a running fiber"); }
inline void e5m2_e4m3(float c[4], const uint32_t a[4], const uint32_t b[2]) { fp8_f32<true, false>(c, a, b, "mma_ada::e5m2_e4m3 outside a running fiber"); }

inline uint16_t cut_f16_rne(int64_t sum, int32_t top, int kFrac) {
  if (sum == 0) return 0u;
  const uint32_t sign = sum < 0 ? 0x8000u : 0u;
  const uint64_t m = static_cast<uint64_t>(sum < 0 ? -sum : sum);
  const int32_t grid = top - kFrac, normal = grid + (64 - __builtin_clzll(m)) - 11;
  const int32_t last = normal < -24 ? -24 : normal, by = last - grid;
  if (last + 25 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  uint32_t kept = 0;
  if (by >= 64) {
    kept = 0u;
  } else if (by > 0) {
    kept = static_cast<uint32_t>(m >> by);
    const uint64_t rem = m & ((1ull << by) - 1ull), half = 1ull << (by - 1);
    if (rem > half || (rem == half && (kept & 1u))) ++kept;
  } else {
    kept = static_cast<uint32_t>(m << -by);
  }
  const uint32_t em = (static_cast<uint32_t>(last + 24) << 10) + kept;
  return static_cast<uint16_t>(em >= 0x7C00u ? (sign | 0x7C00u) : (sign | em));
}

template <int N, int kFrac, int kProdF>
inline uint16_t f16_acc_pass(uint16_t h, const tensor::Factor* x, const tensor::Factor* y) {
  const tensor::Factor from = tensor::factor<5, 10>(h);
  bool nan = from.kind == tensor::Factor::nan;
  bool inf[2] = {from.kind == tensor::Factor::infinite && (h & 0x8000u) == 0u,
                 from.kind == tensor::Factor::infinite && (h & 0x8000u) != 0u};
  bool all_fin = from.kind == tensor::Factor::finite;
  for (int k = 0; k < N; k++) {
    if (x[k].kind == tensor::Factor::finite && y[k].kind == tensor::Factor::finite) continue;
    all_fin = false;
    nan |= x[k].kind == tensor::Factor::nan || y[k].kind == tensor::Factor::nan || x[k].mantissa == 0 || y[k].mantissa == 0;
    inf[(x[k].mantissa < 0) != (y[k].mantissa < 0)] = true;
  }
  if (!all_fin) {
    if (nan || (inf[0] && inf[1])) return 0x7FFFu;
    return inf[0] ? 0x7C00u : 0xFC00u;
  }
  int32_t product[N], exponent[N], top = INT32_MIN;
  for (int k = 0; k < N; k++) {
    product[k] = x[k].mantissa * y[k].mantissa;
    exponent[k] = x[k].exponent + y[k].exponent;
    const int32_t e = product[k] ? exponent[k] : INT32_MIN;
    top = e > top ? e : top;
  }
  if (from.mantissa && from.exponent > top) top = from.exponent;
  if (top == INT32_MIN) return 0u;
  int64_t sum = from.mantissa ? tensor::aligned<10, kFrac>(from.mantissa, from.exponent, top) : 0;
  for (int k = 0; k < N; k++)
    sum += product[k] ? tensor::aligned<kProdF, kFrac>(product[k], exponent[k], top) : 0;
  return cut_f16_rne(sum, top, kFrac);
}

inline void f16_acc_warp(Lane* const l[32]) {
  tensor::Factor a[16][16], b[8][16];
  for (uint32_t t = 0; t < 32; t++) {
    const uint32_t *in = l[t]->in, q = 2 * (t % 4);
    for (uint32_t e = 0; e < 8; e++)
      a[t / 4 + 8 * (e / 2 % 2)][q + e % 2 + 8 * (e / 4)] = tensor::factor<5, 10>(in[2 + e / 2] >> (16 * (e % 2)) & 0xFFFFu);
    for (uint32_t e = 0; e < 4; e++)
      b[t / 4][8 * (e / 2) + q + e % 2] = tensor::factor<5, 10>(in[6 + e / 2] >> (16 * (e % 2)) & 0xFFFFu);
  }
  for (uint32_t t = 0; t < 32; t++) {
    uint32_t out[2] = {};
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = t / 4 + 8 * (r / 2), col = 2 * (t % 4) + r % 2;
      uint16_t h = static_cast<uint16_t>((l[t]->in[r / 2] >> (16 * (r % 2))) & 0xFFFFu);
      h = f16_acc_pass<8, 24, 20>(h, a[row], b[col]);
      h = f16_acc_pass<8, 24, 20>(h, a[row] + 8, b[col] + 8);
      out[r / 2] |= static_cast<uint32_t>(h) << (16 * (r % 2));
    }
    l[t]->out[0] = out[0];
    l[t]->out[1] = out[1];
  }
}

template <bool A5, bool B5>
inline void fp8_f16_warp(Lane* const l[32]) {
  tensor::Factor a[16][32], b[8][32];
  for (uint32_t i = 0; i < 32; i++) {
    const uint32_t *in = l[i]->in, g = i / 4, t = i % 4;
    for (uint32_t j = 0; j < 4; j++) {
      for (uint32_t r = 0; r < 4; r++) {
        const uint32_t v = in[2 + r] >> (8 * j) & 255u;
        a[g + 8 * (r % 2)][16 * (r / 2) + 4 * t + j] = A5 ? factor_e5m2(v) : tensor::factor_e4m3(v);
      }
      for (uint32_t r = 0; r < 2; r++) {
        const uint32_t v = in[6 + r] >> (8 * j) & 255u;
        b[g][16 * r + 4 * t + j] = B5 ? factor_e5m2(v) : tensor::factor_e4m3(v);
      }
    }
  }
  constexpr int kProdF = (A5 ? 2 : 3) + (B5 ? 2 : 3);
  for (uint32_t i = 0; i < 32; i++) {
    uint32_t out[2] = {};
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = i / 4 + 8 * (r / 2), col = 2 * (i % 4) + r % 2;
      uint16_t h = static_cast<uint16_t>((l[i]->in[r / 2] >> (16 * (r % 2))) & 0xFFFFu);
      h = f16_acc_pass<16, 13, kProdF>(h, a[row], b[col]);
      h = f16_acc_pass<16, 13, kProdF>(h, a[row] + 16, b[col] + 16);
      out[r / 2] |= static_cast<uint32_t>(h) << (16 * (r % 2));
    }
    l[i]->out[0] = out[0];
    l[i]->out[1] = out[1];
  }
}

inline void f16_acc(uint32_t c[2], const uint32_t a[4], const uint32_t b[2]) {
  check_args(c, a, b, "mma_ada::f16_acc outside a running fiber");
  uint32_t in[8];
  memcpy(in, c, 8);
  memcpy(in + 2, a, 16);
  memcpy(in + 6, b, 8);
  memcpy(c, warp_op(f16_acc_warp, in, 8).out, 8);
}

template <bool A5, bool B5>
inline void fp8_f16(uint32_t c[2], const uint32_t a[4], const uint32_t b[2], const char* name) {
  check_args(c, a, b, name);
  uint32_t in[8];
  memcpy(in, c, 8);
  memcpy(in + 2, a, 16);
  memcpy(in + 6, b, 8);
  memcpy(c, warp_op(fp8_f16_warp<A5, B5>, in, 8).out, 8);
}

inline void e4m3_f16(uint32_t c[2], const uint32_t a[4], const uint32_t b[2]) { fp8_f16<false, false>(c, a, b, "mma_ada::e4m3_f16 outside a running fiber"); }
inline void e5m2_f16(uint32_t c[2], const uint32_t a[4], const uint32_t b[2]) { fp8_f16<true, true>(c, a, b, "mma_ada::e5m2_f16 outside a running fiber"); }
inline void e4m3_e5m2_f16(uint32_t c[2], const uint32_t a[4], const uint32_t b[2]) { fp8_f16<false, true>(c, a, b, "mma_ada::e4m3_e5m2_f16 outside a running fiber"); }
inline void e5m2_e4m3_f16(uint32_t c[2], const uint32_t a[4], const uint32_t b[2]) { fp8_f16<true, false>(c, a, b, "mma_ada::e5m2_e4m3_f16 outside a running fiber"); }

// 2:4 structured sparse MMA (and 1:2 for TF32), plus m16n8k8 dense shapes verified on sm_89.
// Note: mma.sp with FP8 inputs and FP16 accumulator is rejected by ptxas 13.5 on sm_89.
inline uint32_t check_psel(Lane* const l[32], uint32_t idx, uint32_t max_psel) {
  const uint32_t psel = l[0]->in[idx];
  if (psel > max_psel) stop("mma_ada: invalid sparsity selector");
  for (uint32_t i = 1; i < 32; i++)
    if (l[i]->in[idx] != psel) stop("mma_ada: invalid sparsity selector");
  return psel;
}

inline uint32_t tf32_sp_slot(uint32_t nib) {
  if (nib == 0x4u) return 0u;
  if (nib == 0xEu) return 1u;
  stop("mma_ada: invalid tf32 sparse metadata");
}

inline void check_2of4_distinct(uint32_t sel) {
  if ((sel & 3u) == ((sel >> 2) & 3u)) stop("mma_ada: invalid 2:4 sparse metadata");
}

template <int N, int kFrac, int kProdF>
inline float f32_acc_pass(float acc, const tensor::Factor* x, const tensor::Factor* y) {
  const uint32_t from_bits = bits<uint32_t>(acc);
  bool finite = (from_bits & 0x7F800000u) != 0x7F800000u;
  for (int k = 0; k < N; k++)
    finite &= x[k].kind == tensor::Factor::finite && y[k].kind == tensor::Factor::finite;
  if (!finite) {
    bool nan = (from_bits & 0x7FFFFFFFu) > 0x7F800000u;
    bool inf[2] = {from_bits == 0x7F800000u, from_bits == 0xFF800000u};
    for (int k = 0; k < N; k++) {
      if (x[k].kind == tensor::Factor::finite && y[k].kind == tensor::Factor::finite) continue;
      nan |= x[k].kind == tensor::Factor::nan || y[k].kind == tensor::Factor::nan || x[k].mantissa == 0 || y[k].mantissa == 0;
      inf[(x[k].mantissa < 0) != (y[k].mantissa < 0)] = true;
    }
    return (nan || (inf[0] && inf[1])) ? bits<float>(kNan)
                                       : (inf[0] || inf[1]) ? bits<float>(inf[0] ? 0x7F800000u : 0xFF800000u) : acc;
  }
  const tensor::Factor from = tensor::factor<8, 23>(from_bits);
  int32_t product[N], exponent[N], top = INT32_MIN;
  for (int k = 0; k < N; k++) {
    product[k] = x[k].mantissa * y[k].mantissa;
    exponent[k] = x[k].exponent + y[k].exponent;
    const int32_t e = product[k] ? exponent[k] : INT32_MIN;
    top = e > top ? e : top;
  }
  if (from.mantissa && from.exponent > top) top = from.exponent;
  if (top == INT32_MIN) return 0.0f;
  int64_t sum = from.mantissa ? tensor::aligned<23, kFrac>(from.mantissa, from.exponent, top) : 0;
  for (int k = 0; k < N; k++)
    sum += product[k] ? tensor::aligned<kProdF, kFrac>(product[k], exponent[k], top) : 0;
  return tensor::cut<kFrac, (kFrac == 13 ? 14 : 24)>(sum, top);
}

template <int E, int M>
inline void sp_k32_f32_warp(Lane* const l[32]) {
  const uint32_t psel = check_psel(l, 13, 1u);
  tensor::Factor a[16][32] = {}, b[8][32] = {};
  for (uint32_t i = 0; i < 32; i++) {
    const uint32_t *in = l[i]->in, g = i / 4, t = i % 4;
    for (uint32_t h = 0; h < 2; h++) {
      const uint32_t meta = l[g * 4 + 2u * psel + h]->in[12];
      for (uint32_t rr = 0; rr < 2; rr++) {
        const uint32_t sel = (meta >> (16 * rr + 4 * t)) & 0xFu;
        check_2of4_distinct(sel);
        const uint32_t w = in[2 * h + rr];
        a[g + 8 * rr][16 * h + 4 * t + (sel & 3u)] = tensor::factor<E, M>(w & 0xFFFFu);
        a[g + 8 * rr][16 * h + 4 * t + ((sel >> 2) & 3u)] = tensor::factor<E, M>(w >> 16);
      }
    }
    for (uint32_t reg = 0; reg < 4; reg++) {
      const uint32_t w = in[4 + reg];
      b[g][8 * reg + 2 * t] = tensor::factor<E, M>(w & 0xFFFFu);
      b[g][8 * reg + 2 * t + 1] = tensor::factor<E, M>(w >> 16);
    }
  }
  for (uint32_t i = 0; i < 32; i++) {
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = i / 4 + 8 * (r / 2), col = 2 * (i % 4) + r % 2;
      float acc = bits<float>(l[i]->in[8 + r]);
      for (int p = 0; p < 2; p++)
        acc = f32_acc_pass<16, 24, 2 * M>(acc, a[row] + 16 * p, b[col] + 16 * p);
      l[i]->out[r] = bits<uint32_t>(acc);
    }
  }
}

inline void sp_f16_f16_k32_warp(Lane* const l[32]) {
  const uint32_t psel = check_psel(l, 11, 1u);
  tensor::Factor a[16][32] = {}, b[8][32] = {};
  for (uint32_t i = 0; i < 32; i++) {
    const uint32_t *in = l[i]->in, g = i / 4, t = i % 4;
    for (uint32_t h = 0; h < 2; h++) {
      const uint32_t meta = l[g * 4 + 2u * psel + h]->in[10];
      for (uint32_t rr = 0; rr < 2; rr++) {
        const uint32_t sel = (meta >> (16 * rr + 4 * t)) & 0xFu;
        check_2of4_distinct(sel);
        const uint32_t w = in[2 * h + rr];
        a[g + 8 * rr][16 * h + 4 * t + (sel & 3u)] = tensor::factor<5, 10>(w & 0xFFFFu);
        a[g + 8 * rr][16 * h + 4 * t + ((sel >> 2) & 3u)] = tensor::factor<5, 10>(w >> 16);
      }
    }
    for (uint32_t reg = 0; reg < 4; reg++) {
      const uint32_t w = in[4 + reg];
      b[g][8 * reg + 2 * t] = tensor::factor<5, 10>(w & 0xFFFFu);
      b[g][8 * reg + 2 * t + 1] = tensor::factor<5, 10>(w >> 16);
    }
  }
  for (uint32_t i = 0; i < 32; i++) {
    uint32_t out[2] = {};
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = i / 4 + 8 * (r / 2), col = 2 * (i % 4) + r % 2;
      uint16_t h = static_cast<uint16_t>((l[i]->in[8 + r / 2] >> (16 * (r % 2))) & 0xFFFFu);
      h = f16_acc_pass<16, 24, 20>(h, a[row], b[col]);
      h = f16_acc_pass<16, 24, 20>(h, a[row] + 16, b[col] + 16);
      out[r / 2] |= static_cast<uint32_t>(h) << (16 * (r % 2));
    }
    l[i]->out[0] = out[0];
    l[i]->out[1] = out[1];
  }
}

template <bool A5, bool B5>
inline void sp_fp8_k64_warp(Lane* const l[32]) {
  (void)check_psel(l, 13, 0u);
  tensor::Factor a[16][64] = {}, b[8][64] = {};
  for (uint32_t i = 0; i < 32; i++) {
    const uint32_t *in = l[i]->in, g = i / 4, t = i % 4;
    for (uint32_t h = 0; h < 2; h++) {
      for (uint32_t rr = 0; rr < 2; rr++) {
        const uint32_t meta = l[g * 4 + 2 * h + rr]->in[12];
        const uint32_t w = in[2 * h + rr];
        for (uint32_t p = 0; p < 2; p++) {
          const uint32_t sel = (meta >> (8 * t + 4 * p)) & 0xFu;
          check_2of4_distinct(sel);
          const uint32_t base_k = 32 * h + 8 * t + 4 * p;
          const uint32_t v0 = (w >> (8 * (2 * p))) & 255u, v1 = (w >> (8 * (2 * p + 1))) & 255u;
          a[g + 8 * rr][base_k + (sel & 3u)] = A5 ? factor_e5m2(v0) : tensor::factor_e4m3(v0);
          a[g + 8 * rr][base_k + ((sel >> 2) & 3u)] = A5 ? factor_e5m2(v1) : tensor::factor_e4m3(v1);
        }
      }
    }
    for (uint32_t reg = 0; reg < 4; reg++) {
      const uint32_t w = in[4 + reg];
      for (uint32_t j = 0; j < 4; j++) {
        const uint32_t v = (w >> (8 * j)) & 255u;
        b[g][16 * reg + 4 * t + j] = B5 ? factor_e5m2(v) : tensor::factor_e4m3(v);
      }
    }
  }
  constexpr int kProdF = (A5 ? 2 : 3) + (B5 ? 2 : 3);
  for (uint32_t i = 0; i < 32; i++) {
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = i / 4 + 8 * (r / 2), col = 2 * (i % 4) + r % 2;
      float acc = bits<float>(l[i]->in[8 + r]);
      for (int p = 0; p < 2; p++)
        acc = f32_acc_pass<32, 13, kProdF>(acc, a[row] + 32 * p, b[col] + 32 * p);
      l[i]->out[r] = bits<uint32_t>(acc);
    }
  }
}

template <int E, int M>
inline void sp_k16_f32_warp(Lane* const l[32]) {
  const uint32_t psel = check_psel(l, 9, 3u);
  tensor::Factor a[16][16] = {}, b[8][16] = {};
  for (uint32_t i = 0; i < 32; i++) {
    const uint32_t *in = l[i]->in, g = i / 4, t = i % 4;
    const uint32_t meta = l[g * 4 + psel]->in[8];
    for (uint32_t rr = 0; rr < 2; rr++) {
      const uint32_t sel = (meta >> (16 * rr + 4 * t)) & 0xFu;
      check_2of4_distinct(sel);
      const uint32_t w = in[rr];
      a[g + 8 * rr][4 * t + (sel & 3u)] = tensor::factor<E, M>(w & 0xFFFFu);
      a[g + 8 * rr][4 * t + ((sel >> 2) & 3u)] = tensor::factor<E, M>(w >> 16);
    }
    for (uint32_t reg = 0; reg < 2; reg++) {
      const uint32_t w = in[2 + reg];
      b[g][8 * reg + 2 * t] = tensor::factor<E, M>(w & 0xFFFFu);
      b[g][8 * reg + 2 * t + 1] = tensor::factor<E, M>(w >> 16);
    }
  }
  for (uint32_t i = 0; i < 32; i++) {
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = i / 4 + 8 * (r / 2), col = 2 * (i % 4) + r % 2;
      l[i]->out[r] = bits<uint32_t>(f32_acc_pass<16, 24, 2 * M>(bits<float>(l[i]->in[4 + r]), a[row], b[col]));
    }
  }
}

template <int E, int M>
inline void k8_f32_warp(Lane* const l[32]) {
  tensor::Factor a[16][8], b[8][8];
  for (uint32_t i = 0; i < 32; i++) {
    const uint32_t *in = l[i]->in, g = i / 4, t = i % 4;
    for (uint32_t rr = 0; rr < 2; rr++) {
      a[g + 8 * rr][2 * t] = tensor::factor<E, M>(in[rr] & 0xFFFFu);
      a[g + 8 * rr][2 * t + 1] = tensor::factor<E, M>(in[rr] >> 16);
    }
    b[g][2 * t] = tensor::factor<E, M>(in[2] & 0xFFFFu);
    b[g][2 * t + 1] = tensor::factor<E, M>(in[2] >> 16);
  }
  for (uint32_t i = 0; i < 32; i++) {
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = i / 4 + 8 * (r / 2), col = 2 * (i % 4) + r % 2;
      l[i]->out[r] = bits<uint32_t>(f32_acc_pass<8, 24, 2 * M>(bits<float>(l[i]->in[3 + r]), a[row], b[col]));
    }
  }
}

inline void fp16_f16_k8_warp(Lane* const l[32]) {
  tensor::Factor a[16][8], b[8][8];
  for (uint32_t i = 0; i < 32; i++) {
    const uint32_t *in = l[i]->in, g = i / 4, t = i % 4;
    for (uint32_t rr = 0; rr < 2; rr++) {
      a[g + 8 * rr][2 * t] = tensor::factor<5, 10>(in[rr] & 0xFFFFu);
      a[g + 8 * rr][2 * t + 1] = tensor::factor<5, 10>(in[rr] >> 16);
    }
    b[g][2 * t] = tensor::factor<5, 10>(in[2] & 0xFFFFu);
    b[g][2 * t + 1] = tensor::factor<5, 10>(in[2] >> 16);
  }
  for (uint32_t i = 0; i < 32; i++) {
    uint32_t out[2] = {};
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = i / 4 + 8 * (r / 2), col = 2 * (i % 4) + r % 2;
      uint16_t h = static_cast<uint16_t>((l[i]->in[3 + r / 2] >> (16 * (r % 2))) & 0xFFFFu);
      h = f16_acc_pass<8, 24, 20>(h, a[row], b[col]);
      out[r / 2] |= static_cast<uint32_t>(h) << (16 * (r % 2));
    }
    l[i]->out[0] = out[0];
    l[i]->out[1] = out[1];
  }
}

inline void sp_f16_k32(float c[4], const uint32_t a[4], const uint32_t b[4], uint32_t meta, uint32_t psel = 0) {
  check_args(c, a, b, "mma_ada::sp_f16_k32 outside a running fiber");
  uint32_t in[14];
  memcpy(in, a, 16); memcpy(in + 4, b, 16); memcpy(in + 8, c, 16);
  in[12] = meta; in[13] = psel;
  memcpy(c, warp_op(sp_k32_f32_warp<5, 10>, in, 14).out, 16);
}

inline void sp_bf16_k32(float c[4], const uint32_t a[4], const uint32_t b[4], uint32_t meta, uint32_t psel = 0) {
  check_args(c, a, b, "mma_ada::sp_bf16_k32 outside a running fiber");
  uint32_t in[14];
  memcpy(in, a, 16); memcpy(in + 4, b, 16); memcpy(in + 8, c, 16);
  in[12] = meta; in[13] = psel;
  memcpy(c, warp_op(sp_k32_f32_warp<8, 7>, in, 14).out, 16);
}

inline void sp_f16_f16_k32(uint32_t c[2], const uint32_t a[4], const uint32_t b[4], uint32_t meta, uint32_t psel = 0) {
  check_args(c, a, b, "mma_ada::sp_f16_f16_k32 outside a running fiber");
  uint32_t in[12];
  memcpy(in, a, 16); memcpy(in + 4, b, 16); memcpy(in + 8, c, 8);
  in[10] = meta; in[11] = psel;
  memcpy(c, warp_op(sp_f16_f16_k32_warp, in, 12).out, 8);
}

inline void sp_e4m3_k64(float c[4], const uint32_t a[4], const uint32_t b[4], uint32_t meta, uint32_t psel = 0) {
  check_args(c, a, b, "mma_ada::sp_e4m3_k64 outside a running fiber");
  uint32_t in[14];
  memcpy(in, a, 16); memcpy(in + 4, b, 16); memcpy(in + 8, c, 16);
  in[12] = meta; in[13] = psel;
  memcpy(c, warp_op(sp_fp8_k64_warp<false, false>, in, 14).out, 16);
}

inline void sp_e5m2_k64(float c[4], const uint32_t a[4], const uint32_t b[4], uint32_t meta, uint32_t psel = 0) {
  check_args(c, a, b, "mma_ada::sp_e5m2_k64 outside a running fiber");
  uint32_t in[14];
  memcpy(in, a, 16); memcpy(in + 4, b, 16); memcpy(in + 8, c, 16);
  in[12] = meta; in[13] = psel;
  memcpy(c, warp_op(sp_fp8_k64_warp<true, true>, in, 14).out, 16);
}

inline void sp_e4m3_e5m2_k64(float c[4], const uint32_t a[4], const uint32_t b[4], uint32_t meta, uint32_t psel = 0) {
  check_args(c, a, b, "mma_ada::sp_e4m3_e5m2_k64 outside a running fiber");
  uint32_t in[14];
  memcpy(in, a, 16); memcpy(in + 4, b, 16); memcpy(in + 8, c, 16);
  in[12] = meta; in[13] = psel;
  memcpy(c, warp_op(sp_fp8_k64_warp<false, true>, in, 14).out, 16);
}

inline void sp_e5m2_e4m3_k64(float c[4], const uint32_t a[4], const uint32_t b[4], uint32_t meta, uint32_t psel = 0) {
  check_args(c, a, b, "mma_ada::sp_e5m2_e4m3_k64 outside a running fiber");
  uint32_t in[14];
  memcpy(in, a, 16); memcpy(in + 4, b, 16); memcpy(in + 8, c, 16);
  in[12] = meta; in[13] = psel;
  memcpy(c, warp_op(sp_fp8_k64_warp<true, false>, in, 14).out, 16);
}

inline void sp_f16_k16(float c[4], const uint32_t a[2], const uint32_t b[2], uint32_t meta, uint32_t psel = 0) {
  check_args(c, a, b, "mma_ada::sp_f16_k16 outside a running fiber");
  uint32_t in[10];
  memcpy(in, a, 8); memcpy(in + 2, b, 8); memcpy(in + 4, c, 16);
  in[8] = meta; in[9] = psel;
  memcpy(c, warp_op(sp_k16_f32_warp<5, 10>, in, 10).out, 16);
}

inline void sp_bf16_k16(float c[4], const uint32_t a[2], const uint32_t b[2], uint32_t meta, uint32_t psel = 0) {
  check_args(c, a, b, "mma_ada::sp_bf16_k16 outside a running fiber");
  uint32_t in[10];
  memcpy(in, a, 8); memcpy(in + 2, b, 8); memcpy(in + 4, c, 16);
  in[8] = meta; in[9] = psel;
  memcpy(c, warp_op(sp_k16_f32_warp<8, 7>, in, 10).out, 16);
}

inline void fp16_k8(float c[4], const uint32_t a[2], uint32_t b0) {
  check_args(c, a, "mma_ada::fp16_k8 outside a running fiber");
  uint32_t in[7];
  memcpy(in, a, 8); in[2] = b0; memcpy(in + 3, c, 16);
  memcpy(c, warp_op(k8_f32_warp<5, 10>, in, 7).out, 16);
}

inline void bf16_k8(float c[4], const uint32_t a[2], uint32_t b0) {
  check_args(c, a, "mma_ada::bf16_k8 outside a running fiber");
  uint32_t in[7];
  memcpy(in, a, 8); in[2] = b0; memcpy(in + 3, c, 16);
  memcpy(c, warp_op(k8_f32_warp<8, 7>, in, 7).out, 16);
}

inline void fp16_f16_k8(uint32_t c[2], const uint32_t a[2], uint32_t b0) {
  check_args(c, a, "mma_ada::fp16_f16_k8 outside a running fiber");
  uint32_t in[5];
  memcpy(in, a, 8); in[2] = b0; memcpy(in + 3, c, 8);
  memcpy(c, warp_op(fp16_f16_k8_warp, in, 5).out, 8);
}

/* TF32 drops the low 13 mantissa bits of binary32 (RTZ mask 0xFFFFE000u). */
inline tensor::Factor factor_tf32(uint32_t word) { return tensor::factor<8, 10>((word >> 13) & 0x7FFFFu); }

inline void sp_tf32_k16_warp(Lane* const l[32]) {
  const uint32_t psel = check_psel(l, 13, 1u);
  tensor::Factor a[16][16] = {}, b[8][16] = {};
  for (uint32_t i = 0; i < 32; i++) {
    const uint32_t *in = l[i]->in, g = i / 4, t = i % 4;
    for (uint32_t h = 0; h < 2; h++) {
      const uint32_t meta = l[g * 4 + 2u * psel + h]->in[12];
      for (uint32_t rr = 0; rr < 2; rr++) {
        const uint32_t slot = tf32_sp_slot((meta >> (16 * rr + 4 * t)) & 0xFu);
        a[g + 8 * rr][8 * h + 2 * t + slot] = factor_tf32(in[2 * h + rr]);
      }
    }
    for (uint32_t reg = 0; reg < 4; reg++) b[g][4 * reg + t] = factor_tf32(in[4 + reg]);
  }
  for (uint32_t i = 0; i < 32; i++) {
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = i / 4 + 8 * (r / 2), col = 2 * (i % 4) + r % 2;
      float acc = bits<float>(l[i]->in[8 + r]);
      for (int p = 0; p < 2; p++)
        acc = f32_acc_pass<8, 24, 20>(acc, a[row] + 8 * p, b[col] + 8 * p);
      l[i]->out[r] = bits<uint32_t>(acc);
    }
  }
}

inline void sp_tf32_k8_warp(Lane* const l[32]) {
  const uint32_t psel = check_psel(l, 9, 3u);
  tensor::Factor a[16][8] = {}, b[8][8] = {};
  for (uint32_t i = 0; i < 32; i++) {
    const uint32_t *in = l[i]->in, g = i / 4, t = i % 4;
    const uint32_t meta = l[g * 4 + psel]->in[8];
    for (uint32_t rr = 0; rr < 2; rr++) {
      const uint32_t slot = tf32_sp_slot((meta >> (16 * rr + 4 * t)) & 0xFu);
      a[g + 8 * rr][2 * t + slot] = factor_tf32(in[rr]);
    }
    for (uint32_t reg = 0; reg < 2; reg++) b[g][4 * reg + t] = factor_tf32(in[2 + reg]);
  }
  for (uint32_t i = 0; i < 32; i++) {
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = i / 4 + 8 * (r / 2), col = 2 * (i % 4) + r % 2;
      l[i]->out[r] = bits<uint32_t>(f32_acc_pass<8, 24, 20>(bits<float>(l[i]->in[4 + r]), a[row], b[col]));
    }
  }
}

inline void sp_tf32_k16(float c[4], const uint32_t a[4], const uint32_t b[4], uint32_t meta, uint32_t psel = 0) {
  check_args(c, a, b, "mma_ada::sp_tf32_k16 outside a running fiber");
  uint32_t in[14];
  memcpy(in, a, 16); memcpy(in + 4, b, 16); memcpy(in + 8, c, 16);
  in[12] = meta; in[13] = psel;
  memcpy(c, warp_op(sp_tf32_k16_warp, in, 14).out, 16);
}

inline void sp_tf32_k8(float c[4], const uint32_t a[2], const uint32_t b[2], uint32_t meta, uint32_t psel = 0) {
  check_args(c, a, b, "mma_ada::sp_tf32_k8 outside a running fiber");
  uint32_t in[10];
  memcpy(in, a, 8); memcpy(in + 2, b, 8); memcpy(in + 4, c, 16);
  in[8] = meta; in[9] = psel;
  memcpy(c, warp_op(sp_tf32_k8_warp, in, 10).out, 16);
}

inline void tf32_warp(Lane* const l[32]) {
  tensor::Factor a[16][8], b[8][8];
  for (uint32_t lane = 0; lane < 32; lane++) {
    const uint32_t *in = l[lane]->in, g = lane / 4, t = lane % 4;
    for (uint32_t h = 0; h < 2; h++) {
      a[g][4 * h + t] = factor_tf32(in[4 + 2 * h]);
      a[g + 8][4 * h + t] = factor_tf32(in[4 + 2 * h + 1]);
      b[g][4 * h + t] = factor_tf32(in[8 + h]);
    }
  }
  for (uint32_t lane = 0; lane < 32; lane++) {
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = lane / 4 + 8 * (r / 2), col = 2 * (lane % 4) + r % 2;
      float acc = bits<float>(l[lane]->in[r]);
      for (int p = 0; p < 2; p++) {
        bool finite = (bits<uint32_t>(acc) & 0x7F800000u) != 0x7F800000u;
        for (int k = 0; k < 4; k++)
          finite &= a[row][4 * p + k].kind == tensor::Factor::finite && b[col][4 * p + k].kind == tensor::Factor::finite;
        acc = finite ? tensor::add<10, 4, 24, 24>(acc, a[row] + 4 * p, b[col] + 4 * p, 0)
                     : tensor::add_any<10, 4, 24, 24>(acc, a[row] + 4 * p, b[col] + 4 * p, 0);
      }
      l[lane]->out[r] = bits<uint32_t>(acc);
    }
  }
}

inline void tf32(float c[4], const uint32_t a[4], const uint32_t b[2]) {
  check_args(c, a, b, "mma_ada::tf32 outside a running fiber");
  uint32_t in[10];
  memcpy(in, c, 16);
  memcpy(in + 4, a, 16);
  memcpy(in + 8, b, 8);
  memcpy(c, warp_op(tf32_warp, in, 10).out, 16);
}

// Dense single-pass shapes verified natively on sm_89 (QMMA.16816, HMMA.1684.TF32, HMMA.SP.16816.F16).
template <bool A5, bool B5>
inline void fp8_k16_f32_warp(Lane* const l[32]) {
  tensor::Factor a[16][16], b[8][16];
  for (uint32_t i = 0; i < 32; i++) {
    const uint32_t *in = l[i]->in, g = i / 4, t = i % 4;
    for (uint32_t j = 0; j < 4; j++) {
      for (uint32_t r = 0; r < 2; r++) {
        const uint32_t v = in[r] >> (8 * j) & 255u;
        a[g + 8 * r][4 * t + j] = A5 ? factor_e5m2(v) : tensor::factor_e4m3(v);
      }
      const uint32_t bv = in[2] >> (8 * j) & 255u;
      b[g][4 * t + j] = B5 ? factor_e5m2(bv) : tensor::factor_e4m3(bv);
    }
  }
  constexpr int kProdF = (A5 ? 2 : 3) + (B5 ? 2 : 3);
  for (uint32_t i = 0; i < 32; i++) {
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = i / 4 + 8 * (r / 2), col = 2 * (i % 4) + r % 2;
      l[i]->out[r] = bits<uint32_t>(f32_acc_pass<16, 13, kProdF>(bits<float>(l[i]->in[3 + r]), a[row], b[col]));
    }
  }
}

template <bool A5, bool B5>
inline void fp8_k16_f16_warp(Lane* const l[32]) {
  tensor::Factor a[16][16], b[8][16];
  for (uint32_t i = 0; i < 32; i++) {
    const uint32_t *in = l[i]->in, g = i / 4, t = i % 4;
    for (uint32_t j = 0; j < 4; j++) {
      for (uint32_t r = 0; r < 2; r++) {
        const uint32_t v = in[r] >> (8 * j) & 255u;
        a[g + 8 * r][4 * t + j] = A5 ? factor_e5m2(v) : tensor::factor_e4m3(v);
      }
      const uint32_t bv = in[2] >> (8 * j) & 255u;
      b[g][4 * t + j] = B5 ? factor_e5m2(bv) : tensor::factor_e4m3(bv);
    }
  }
  constexpr int kProdF = (A5 ? 2 : 3) + (B5 ? 2 : 3);
  for (uint32_t i = 0; i < 32; i++) {
    uint32_t out[2] = {};
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = i / 4 + 8 * (r / 2), col = 2 * (i % 4) + r % 2;
      uint16_t h = static_cast<uint16_t>((l[i]->in[3 + r / 2] >> (16 * (r % 2))) & 0xFFFFu);
      h = f16_acc_pass<16, 13, kProdF>(h, a[row], b[col]);
      out[r / 2] |= static_cast<uint32_t>(h) << (16 * (r % 2));
    }
    l[i]->out[0] = out[0];
    l[i]->out[1] = out[1];
  }
}

template <bool A5, bool B5>
inline void fp8_k16_f32(float c[4], const uint32_t a[2], uint32_t b0, const char* name) {
  check_args(c, a, name);
  uint32_t in[7];
  memcpy(in, a, 8); in[2] = b0; memcpy(in + 3, c, 16);
  memcpy(c, warp_op(fp8_k16_f32_warp<A5, B5>, in, 7).out, 16);
}

template <bool A5, bool B5>
inline void fp8_k16_f16(uint32_t c[2], const uint32_t a[2], uint32_t b0, const char* name) {
  check_args(c, a, name);
  uint32_t in[5];
  memcpy(in, a, 8); in[2] = b0; memcpy(in + 3, c, 8);
  memcpy(c, warp_op(fp8_k16_f16_warp<A5, B5>, in, 5).out, 8);
}

inline void e4m3_k16(float c[4], const uint32_t a[2], uint32_t b0) { fp8_k16_f32<false, false>(c, a, b0, "mma_ada::e4m3_k16 outside a running fiber"); }
inline void e5m2_k16(float c[4], const uint32_t a[2], uint32_t b0) { fp8_k16_f32<true, true>(c, a, b0, "mma_ada::e5m2_k16 outside a running fiber"); }
inline void e4m3_e5m2_k16(float c[4], const uint32_t a[2], uint32_t b0) { fp8_k16_f32<false, true>(c, a, b0, "mma_ada::e4m3_e5m2_k16 outside a running fiber"); }
inline void e5m2_e4m3_k16(float c[4], const uint32_t a[2], uint32_t b0) { fp8_k16_f32<true, false>(c, a, b0, "mma_ada::e5m2_e4m3_k16 outside a running fiber"); }
inline void e4m3_f16_k16(uint32_t c[2], const uint32_t a[2], uint32_t b0) { fp8_k16_f16<false, false>(c, a, b0, "mma_ada::e4m3_f16_k16 outside a running fiber"); }
inline void e5m2_f16_k16(uint32_t c[2], const uint32_t a[2], uint32_t b0) { fp8_k16_f16<true, true>(c, a, b0, "mma_ada::e5m2_f16_k16 outside a running fiber"); }
inline void e4m3_e5m2_f16_k16(uint32_t c[2], const uint32_t a[2], uint32_t b0) { fp8_k16_f16<false, true>(c, a, b0, "mma_ada::e4m3_e5m2_f16_k16 outside a running fiber"); }
inline void e5m2_e4m3_f16_k16(uint32_t c[2], const uint32_t a[2], uint32_t b0) { fp8_k16_f16<true, false>(c, a, b0, "mma_ada::e5m2_e4m3_f16_k16 outside a running fiber"); }

inline void tf32_k4_warp(Lane* const l[32]) {
  tensor::Factor a[16][4], b[8][4];
  for (uint32_t i = 0; i < 32; i++) {
    const uint32_t *in = l[i]->in, g = i / 4, t = i % 4;
    a[g][t] = factor_tf32(in[0]);
    a[g + 8][t] = factor_tf32(in[1]);
    b[g][t] = factor_tf32(in[2]);
  }
  for (uint32_t i = 0; i < 32; i++) {
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = i / 4 + 8 * (r / 2), col = 2 * (i % 4) + r % 2;
      l[i]->out[r] = bits<uint32_t>(f32_acc_pass<4, 24, 20>(bits<float>(l[i]->in[3 + r]), a[row], b[col]));
    }
  }
}

inline void tf32_k4(float c[4], const uint32_t a[2], uint32_t b0) {
  check_args(c, a, "mma_ada::tf32_k4 outside a running fiber");
  uint32_t in[7];
  memcpy(in, a, 8); in[2] = b0; memcpy(in + 3, c, 16);
  memcpy(c, warp_op(tf32_k4_warp, in, 7).out, 16);
}

inline void sp_f16_f16_k16_warp(Lane* const l[32]) {
  const uint32_t psel = check_psel(l, 7, 3u);
  tensor::Factor a[16][16] = {}, b[8][16] = {};
  for (uint32_t i = 0; i < 32; i++) {
    const uint32_t *in = l[i]->in, g = i / 4, t = i % 4;
    const uint32_t meta = l[g * 4 + psel]->in[6];
    for (uint32_t rr = 0; rr < 2; rr++) {
      const uint32_t sel = (meta >> (16 * rr + 4 * t)) & 0xFu;
      check_2of4_distinct(sel);
      const uint32_t w = in[rr];
      a[g + 8 * rr][4 * t + (sel & 3u)] = tensor::factor<5, 10>(w & 0xFFFFu);
      a[g + 8 * rr][4 * t + ((sel >> 2) & 3u)] = tensor::factor<5, 10>(w >> 16);
    }
    for (uint32_t reg = 0; reg < 2; reg++) {
      const uint32_t w = in[2 + reg];
      b[g][8 * reg + 2 * t] = tensor::factor<5, 10>(w & 0xFFFFu);
      b[g][8 * reg + 2 * t + 1] = tensor::factor<5, 10>(w >> 16);
    }
  }
  for (uint32_t i = 0; i < 32; i++) {
    uint32_t out[2] = {};
    for (uint32_t r = 0; r < 4; r++) {
      const uint32_t row = i / 4 + 8 * (r / 2), col = 2 * (i % 4) + r % 2;
      uint16_t h = static_cast<uint16_t>((l[i]->in[4 + r / 2] >> (16 * (r % 2))) & 0xFFFFu);
      h = f16_acc_pass<16, 24, 20>(h, a[row], b[col]);
      out[r / 2] |= static_cast<uint32_t>(h) << (16 * (r % 2));
    }
    l[i]->out[0] = out[0];
    l[i]->out[1] = out[1];
  }
}

inline void sp_f16_f16_k16(uint32_t c[2], const uint32_t a[2], const uint32_t b[2], uint32_t meta, uint32_t psel = 0) {
  check_args(c, a, b, "mma_ada::sp_f16_f16_k16 outside a running fiber");
  uint32_t in[8];
  memcpy(in, a, 8); memcpy(in + 2, b, 8); memcpy(in + 4, c, 8);
  in[6] = meta; in[7] = psel;
  memcpy(c, warp_op(sp_f16_f16_k16_warp, in, 8).out, 8);
}

}  // namespace mma_ada
}  // namespace emu

#endif
