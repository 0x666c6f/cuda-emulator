// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMU_CUDA_FP6_H
#define CUDA_EMU_CUDA_FP6_H

#include "../small_float.h"

using __nv_fp6_storage_t = uint8_t;
using __nv_fp6x2_storage_t = uint16_t;
using __nv_fp6x4_storage_t = uint32_t;
enum __nv_fp6_interpretation_t { __NV_E2M3, __NV_E3M2 };

namespace emu::small_float {
inline Format format(__nv_fp6_interpretation_t kind) { return kind == __NV_E3M2 ? Format{3, 2} : Format{2, 3}; }
}  // namespace emu::small_float

static inline __nv_fp6_storage_t __nv_cvt_double_to_fp6(double x, __nv_fp6_interpretation_t kind, cudaRoundMode mode) {
  return emu::small_float::narrow<11, 52>(emu::bits<uint64_t>(x), emu::small_float::format(kind), mode);
}
static inline __nv_fp6x2_storage_t __nv_cvt_double2_to_fp6x2(double2 x, __nv_fp6_interpretation_t kind, cudaRoundMode mode) {
  const unsigned lo = __nv_cvt_double_to_fp6(x.x, kind, mode);
  return lo | (__nv_cvt_double_to_fp6(x.y, kind, mode) << 8);
}

static inline __nv_fp6_storage_t __nv_cvt_float_to_fp6(float x, __nv_fp6_interpretation_t kind, cudaRoundMode mode) {
  return emu::small_float::narrow<8, 23>(emu::bits<uint32_t>(x), emu::small_float::format(kind), mode);
}
static inline __nv_fp6x2_storage_t __nv_cvt_float2_to_fp6x2(float2 x, __nv_fp6_interpretation_t kind, cudaRoundMode mode) {
  const unsigned lo = __nv_cvt_float_to_fp6(x.x, kind, mode);
  return lo | (__nv_cvt_float_to_fp6(x.y, kind, mode) << 8);
}

static inline __nv_fp6_storage_t __nv_cvt_halfraw_to_fp6(__half_raw x, __nv_fp6_interpretation_t kind, cudaRoundMode mode) {
  return emu::small_float::narrow<5, 10>(x.x, emu::small_float::format(kind), mode);
}
static inline __nv_fp6x2_storage_t __nv_cvt_halfraw2_to_fp6x2(__half2_raw x, __nv_fp6_interpretation_t kind, cudaRoundMode mode) {
  const unsigned lo = __nv_cvt_halfraw_to_fp6(__half_raw{x.x}, kind, mode);
  return lo | (__nv_cvt_halfraw_to_fp6(__half_raw{x.y}, kind, mode) << 8);
}

static inline __nv_fp6_storage_t __nv_cvt_bfloat16raw_to_fp6(__nv_bfloat16_raw x, __nv_fp6_interpretation_t kind, cudaRoundMode mode) {
  return emu::small_float::narrow<8, 7>(x.x, emu::small_float::format(kind), mode);
}
static inline __nv_fp6x2_storage_t __nv_cvt_bfloat16raw2_to_fp6x2(__nv_bfloat162_raw x, __nv_fp6_interpretation_t kind, cudaRoundMode mode) {
  const unsigned lo = __nv_cvt_bfloat16raw_to_fp6(__nv_bfloat16_raw{x.x}, kind, mode);
  return lo | (__nv_cvt_bfloat16raw_to_fp6(__nv_bfloat16_raw{x.y}, kind, mode) << 8);
}

static inline __half_raw __nv_cvt_fp6_to_halfraw(__nv_fp6_storage_t x, __nv_fp6_interpretation_t kind) {
  return {emu::small_float::expand<10>(x, emu::small_float::format(kind))};
}
static inline __half2_raw __nv_cvt_fp6x2_to_halfraw2(__nv_fp6x2_storage_t x, __nv_fp6_interpretation_t kind) {
  return {__nv_cvt_fp6_to_halfraw(__nv_fp6_storage_t(x), kind).x, __nv_cvt_fp6_to_halfraw(__nv_fp6_storage_t(x >> 8), kind).x};
}

static inline __nv_bfloat16_raw __nv_cvt_fp6_to_bf16raw(__nv_fp6_storage_t x, __nv_fp6_interpretation_t kind) {
  return {emu::small_float::expand<7>(x, emu::small_float::format(kind))};
}
static inline __nv_bfloat162_raw __nv_cvt_fp6x2_to_bf162raw(__nv_fp6x2_storage_t x, __nv_fp6_interpretation_t kind) {
  return {__nv_cvt_fp6_to_bf16raw(__nv_fp6_storage_t(x), kind).x, __nv_cvt_fp6_to_bf16raw(__nv_fp6_storage_t(x >> 8), kind).x};
}

#endif
