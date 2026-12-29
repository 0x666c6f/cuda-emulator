// SPDX-License-Identifier: Apache-2.0
#include "specials.cu"
#include <type_traits>

// Check the function types, including parameters that permit implicit conversions.
#define CHECK(name, signature) static_assert(std::is_same_v<decltype(name), signature>)
CHECK(__nv_cvt_double_to_fp8, __nv_fp8_storage_t(double, __nv_saturation_t, __nv_fp8_interpretation_t));
CHECK(__nv_cvt_double2_to_fp8x2, __nv_fp8x2_storage_t(double2, __nv_saturation_t, __nv_fp8_interpretation_t));
CHECK(__nv_cvt_float_to_fp8, __nv_fp8_storage_t(float, __nv_saturation_t, __nv_fp8_interpretation_t));
CHECK(__nv_cvt_float2_to_fp8x2, __nv_fp8x2_storage_t(float2, __nv_saturation_t, __nv_fp8_interpretation_t));
CHECK(__nv_cvt_halfraw_to_fp8, __nv_fp8_storage_t(__half_raw, __nv_saturation_t, __nv_fp8_interpretation_t));
CHECK(__nv_cvt_halfraw2_to_fp8x2, __nv_fp8x2_storage_t(__half2_raw, __nv_saturation_t, __nv_fp8_interpretation_t));
CHECK(__nv_cvt_bfloat16raw_to_fp8, __nv_fp8_storage_t(__nv_bfloat16_raw, __nv_saturation_t, __nv_fp8_interpretation_t));
CHECK(__nv_cvt_bfloat16raw2_to_fp8x2, __nv_fp8x2_storage_t(__nv_bfloat162_raw, __nv_saturation_t, __nv_fp8_interpretation_t));
CHECK(__nv_cvt_fp8_to_halfraw, __half_raw(__nv_fp8_storage_t, __nv_fp8_interpretation_t));
CHECK(__nv_cvt_fp8_to_bf16raw, __nv_bfloat16_raw(__nv_fp8_storage_t, __nv_fp8_interpretation_t));
CHECK(__nv_cvt_fp8x2_to_halfraw2, __half2_raw(__nv_fp8x2_storage_t, __nv_fp8_interpretation_t));
CHECK(__nv_cvt_fp8x2_to_bf162raw, __nv_bfloat162_raw(__nv_fp8x2_storage_t, __nv_fp8_interpretation_t));
CHECK(__nv_cvt_bfloat16raw_to_e8m0, __nv_fp8_storage_t(__nv_bfloat16_raw, __nv_saturation_t, cudaRoundMode));
CHECK(__nv_cvt_bfloat162raw_to_e8m0x2, __nv_fp8x2_storage_t(__nv_bfloat162_raw, __nv_saturation_t, cudaRoundMode));
CHECK(__nv_cvt_float_to_e8m0, __nv_fp8_storage_t(float, __nv_saturation_t, cudaRoundMode));
CHECK(__nv_cvt_float2_to_e8m0x2, __nv_fp8x2_storage_t(float2, __nv_saturation_t, cudaRoundMode));
CHECK(__nv_cvt_double_to_e8m0, __nv_fp8_storage_t(double, __nv_saturation_t, cudaRoundMode));
CHECK(__nv_cvt_double2_to_e8m0x2, __nv_fp8x2_storage_t(double2, __nv_saturation_t, cudaRoundMode));
CHECK(__nv_cvt_e8m0_to_bf16raw, __nv_bfloat16_raw(__nv_fp8_storage_t));
CHECK(__nv_cvt_e8m0x2_to_bf162raw, __nv_bfloat162_raw(__nv_fp8x2_storage_t));
CHECK(__nv_cvt_halfraw_to_ue5m3, __nv_fp8_storage_t(__half_raw, __nv_saturation_t, cudaRoundMode));
CHECK(__nv_cvt_half2raw_to_ue5m3x2, __nv_fp8x2_storage_t(__half2_raw, __nv_saturation_t, cudaRoundMode));
CHECK(__nv_cvt_bfloat16raw_to_ue5m3, __nv_fp8_storage_t(__nv_bfloat16_raw, __nv_saturation_t, cudaRoundMode));
CHECK(__nv_cvt_bfloat162raw_to_ue5m3x2, __nv_fp8x2_storage_t(__nv_bfloat162_raw, __nv_saturation_t, cudaRoundMode));
CHECK(__nv_cvt_float_to_ue5m3, __nv_fp8_storage_t(float, __nv_saturation_t, cudaRoundMode));
CHECK(__nv_cvt_float2_to_ue5m3x2, __nv_fp8x2_storage_t(float2, __nv_saturation_t, cudaRoundMode));
CHECK(__nv_cvt_double_to_ue5m3, __nv_fp8_storage_t(double, __nv_saturation_t, cudaRoundMode));
CHECK(__nv_cvt_double2_to_ue5m3x2, __nv_fp8x2_storage_t(double2, __nv_saturation_t, cudaRoundMode));
CHECK(__nv_cvt_ue5m3_to_bf16raw, __nv_bfloat16_raw(__nv_fp8_storage_t));
CHECK(__nv_cvt_ue5m3x2_to_bf162raw, __nv_bfloat162_raw(__nv_fp8x2_storage_t));
CHECK(__nv_cvt_ue5m3_to_halfraw, __half_raw(__nv_fp8_storage_t));
CHECK(__nv_cvt_ue5m3x2_to_halfraw2, __half2_raw(__nv_fp8x2_storage_t));
CHECK(__nv_cvt_double_to_fp6, __nv_fp6_storage_t(double, __nv_fp6_interpretation_t, cudaRoundMode));
CHECK(__nv_cvt_double2_to_fp6x2, __nv_fp6x2_storage_t(double2, __nv_fp6_interpretation_t, cudaRoundMode));
CHECK(__nv_cvt_float_to_fp6, __nv_fp6_storage_t(float, __nv_fp6_interpretation_t, cudaRoundMode));
CHECK(__nv_cvt_float2_to_fp6x2, __nv_fp6x2_storage_t(float2, __nv_fp6_interpretation_t, cudaRoundMode));
CHECK(__nv_cvt_halfraw_to_fp6, __nv_fp6_storage_t(__half_raw, __nv_fp6_interpretation_t, cudaRoundMode));
CHECK(__nv_cvt_halfraw2_to_fp6x2, __nv_fp6x2_storage_t(__half2_raw, __nv_fp6_interpretation_t, cudaRoundMode));
CHECK(__nv_cvt_bfloat16raw_to_fp6, __nv_fp6_storage_t(__nv_bfloat16_raw, __nv_fp6_interpretation_t, cudaRoundMode));
CHECK(__nv_cvt_bfloat16raw2_to_fp6x2, __nv_fp6x2_storage_t(__nv_bfloat162_raw, __nv_fp6_interpretation_t, cudaRoundMode));
CHECK(__nv_cvt_fp6_to_halfraw, __half_raw(__nv_fp6_storage_t, __nv_fp6_interpretation_t));
CHECK(__nv_cvt_fp6_to_bf16raw, __nv_bfloat16_raw(__nv_fp6_storage_t, __nv_fp6_interpretation_t));
CHECK(__nv_cvt_fp6x2_to_halfraw2, __half2_raw(__nv_fp6x2_storage_t, __nv_fp6_interpretation_t));
CHECK(__nv_cvt_fp6x2_to_bf162raw, __nv_bfloat162_raw(__nv_fp6x2_storage_t, __nv_fp6_interpretation_t));
CHECK(__nv_cvt_double_to_fp4, __nv_fp4_storage_t(double, __nv_fp4_interpretation_t, cudaRoundMode));
CHECK(__nv_cvt_double2_to_fp4x2, __nv_fp4x2_storage_t(double2, __nv_fp4_interpretation_t, cudaRoundMode));
CHECK(__nv_cvt_float_to_fp4, __nv_fp4_storage_t(float, __nv_fp4_interpretation_t, cudaRoundMode));
CHECK(__nv_cvt_float2_to_fp4x2, __nv_fp4x2_storage_t(float2, __nv_fp4_interpretation_t, cudaRoundMode));
CHECK(__nv_cvt_halfraw_to_fp4, __nv_fp4_storage_t(__half_raw, __nv_fp4_interpretation_t, cudaRoundMode));
CHECK(__nv_cvt_halfraw2_to_fp4x2, __nv_fp4x2_storage_t(__half2_raw, __nv_fp4_interpretation_t, cudaRoundMode));
CHECK(__nv_cvt_bfloat16raw_to_fp4, __nv_fp4_storage_t(__nv_bfloat16_raw, __nv_fp4_interpretation_t, cudaRoundMode));
CHECK(__nv_cvt_bfloat16raw2_to_fp4x2, __nv_fp4x2_storage_t(__nv_bfloat162_raw, __nv_fp4_interpretation_t, cudaRoundMode));
CHECK(__nv_cvt_fp4_to_halfraw, __half_raw(__nv_fp4_storage_t, __nv_fp4_interpretation_t));
CHECK(__nv_cvt_fp4_to_bf16raw, __nv_bfloat16_raw(__nv_fp4_storage_t, __nv_fp4_interpretation_t));
CHECK(__nv_cvt_fp4x2_to_halfraw2, __half2_raw(__nv_fp4x2_storage_t, __nv_fp4_interpretation_t));
CHECK(__nv_cvt_fp4x2_to_bf162raw, __nv_bfloat162_raw(__nv_fp4x2_storage_t, __nv_fp4_interpretation_t));
#undef CHECK
