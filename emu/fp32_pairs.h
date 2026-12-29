// SPDX-License-Identifier: Apache-2.0
#ifndef CUDA_EMU_FP32_PAIRS_H
#define CUDA_EMU_FP32_PAIRS_H
#ifdef CUDA_EMU_CORE_TYPES_ONLY
#include "cuda_core_types.h"
#else
#include "cuda_runtime.h"
#endif
#include "rounding.h"
static inline float2 __ffma2_rn(float2 x, float2 y, float2 z) {
  using namespace emu::rounding;
  return {fma<F32, rn>(x.x, y.x, z.x), fma<F32, rn>(x.y, y.y, z.y)};
}
static inline float2 __ffma2_rz(float2 x, float2 y, float2 z) {
  using namespace emu::rounding;
  return {fma<F32, rz>(x.x, y.x, z.x), fma<F32, rz>(x.y, y.y, z.y)};
}
static inline float2 __ffma2_rd(float2 x, float2 y, float2 z) {
  using namespace emu::rounding;
  return {fma<F32, rd>(x.x, y.x, z.x), fma<F32, rd>(x.y, y.y, z.y)};
}
static inline float2 __ffma2_ru(float2 x, float2 y, float2 z) {
  using namespace emu::rounding;
  return {fma<F32, ru>(x.x, y.x, z.x), fma<F32, ru>(x.y, y.y, z.y)};
}
static inline float2 __fadd2_rn(float2 x, float2 y) {
  using namespace emu::rounding;
  return {add<F32, rn>(x.x, y.x), add<F32, rn>(x.y, y.y)};
}
static inline float2 __fadd2_rz(float2 x, float2 y) {
  using namespace emu::rounding;
  return {add<F32, rz>(x.x, y.x), add<F32, rz>(x.y, y.y)};
}
static inline float2 __fadd2_rd(float2 x, float2 y) {
  using namespace emu::rounding;
  return {add<F32, rd>(x.x, y.x), add<F32, rd>(x.y, y.y)};
}
static inline float2 __fadd2_ru(float2 x, float2 y) {
  using namespace emu::rounding;
  return {add<F32, ru>(x.x, y.x), add<F32, ru>(x.y, y.y)};
}
static inline float2 __fmul2_rn(float2 x, float2 y) {
  using namespace emu::rounding;
  return {mul<F32, rn>(x.x, y.x), mul<F32, rn>(x.y, y.y)};
}
static inline float2 __fmul2_rz(float2 x, float2 y) {
  using namespace emu::rounding;
  return {mul<F32, rz>(x.x, y.x), mul<F32, rz>(x.y, y.y)};
}
static inline float2 __fmul2_rd(float2 x, float2 y) {
  using namespace emu::rounding;
  return {mul<F32, rd>(x.x, y.x), mul<F32, rd>(x.y, y.y)};
}
static inline float2 __fmul2_ru(float2 x, float2 y) {
  using namespace emu::rounding;
  return {mul<F32, ru>(x.x, y.x), mul<F32, ru>(x.y, y.y)};
}
#endif
