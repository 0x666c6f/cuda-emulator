// SPDX-License-Identifier: Apache-2.0
// Translation unit 1 (ascending include order: FP4 -> FP6 -> FP8):
// packs all 11 merged packed FP4/FP6/FP8 types and returns them across the TU boundary.
#define __NV_NO_VECTOR_DEPRECATION_DIAG
#include <cuda_fp4.h>
#include <cuda_fp6.h>
#include <cuda_fp8.h>

__nv_fp4x4_e2m1 pack_fp4x4(float4 v) { return __nv_fp4x4_e2m1(v); }
__nv_fp6x2_e2m3 pack_fp6x2_e2m3(float2 v) { return __nv_fp6x2_e2m3(v); }
__nv_fp6x4_e3m2 pack_fp6x4_e3m2(float4 v) { return __nv_fp6x4_e3m2(v); }
__nv_fp6x4_e2m3 pack_fp6x4_e2m3(float4 v) { return __nv_fp6x4_e2m3(v); }
__nv_fp8x2_e4m3 pack_fp8x2_e4m3(float2 v) { return __nv_fp8x2_e4m3(v); }
__nv_fp8x2_e8m0 pack_fp8x2_e8m0(float2 v) { return __nv_fp8x2_e8m0(v); }
__nv_fp8x2_ue5m3 pack_fp8x2_ue5m3(float2 v) { return __nv_fp8x2_ue5m3(v); }
__nv_fp8x4_e4m3 pack_fp8x4_e4m3(float4 v) { return __nv_fp8x4_e4m3(v); }
__nv_fp8x4_e8m0 pack_fp8x4_e8m0(float4 v) { return __nv_fp8x4_e8m0(v); }
__nv_fp8x4_e5m2 pack_fp8x4_e5m2(float4 v) { return __nv_fp8x4_e5m2(v); }
__nv_fp8x4_ue5m3 pack_fp8x4_ue5m3(float4 v) { return __nv_fp8x4_ue5m3(v); }
