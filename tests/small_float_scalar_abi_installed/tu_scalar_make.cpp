// SPDX-License-Identifier: Apache-2.0
// Translation unit 1 (ascending include order: FP4 -> FP6 -> FP8):
// constructs and echoes all 5 merged scalar small-float classes by value across the TU boundary.
#define __NV_NO_VECTOR_DEPRECATION_DIAG
#include <cuda_fp4.h>
#include <cuda_fp6.h>
#include <cuda_fp8.h>

__nv_fp4_e2m1 make_fp4(float x) { return __nv_fp4_e2m1(x); }
__nv_fp4_e2m1 echo_fp4(__nv_fp4_e2m1 v) { return v; }

__nv_fp6_e3m2 make_fp6(float x) { return __nv_fp6_e3m2(x); }
__nv_fp6_e3m2 echo_fp6(__nv_fp6_e3m2 v) { return v; }

__nv_fp8_e4m3 make_fp8_e4m3(float x) { return __nv_fp8_e4m3(x); }
__nv_fp8_e4m3 echo_fp8_e4m3(__nv_fp8_e4m3 v) { return v; }

__nv_fp8_e8m0 make_fp8_e8m0(float x) { return __nv_fp8_e8m0(x); }
__nv_fp8_e8m0 echo_fp8_e8m0(__nv_fp8_e8m0 v) { return v; }

__nv_fp8_ue5m3 make_fp8_ue5m3(float x) { return __nv_fp8_ue5m3(x); }
__nv_fp8_ue5m3 echo_fp8_ue5m3(__nv_fp8_ue5m3 v) { return v; }
