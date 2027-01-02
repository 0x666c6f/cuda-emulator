// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp4.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {
constexpr uint32_t modes[] = {0, 1, 2, 3, 4, 7, 0x80000000u, 0xffffffffu};
constexpr unsigned mode_count = sizeof(modes) / sizeof(modes[0]);
constexpr unsigned columns = 24;
constexpr unsigned rows_per_mode = 3;

#ifdef __CUDACC__
__host__ __device__
#endif
void probe(uint32_t raw_mode, uint16_t* out) {
  cudaRoundMode mode;
  static_assert(sizeof(mode) == sizeof(raw_mode));
  memcpy(&mode, &raw_mode, sizeof(mode));

  // Exact values in all four source types, on both sides of rounding midpoints.
  const float inputs[] = {1.25f, 1.34375f, 1.4375f};
  for (float x : inputs) {
    const float y = -x;
    const __half2_raw h{__half_as_ushort(__float2half_rn(x)), __half_as_ushort(__float2half_rn(y))};
    const __nv_bfloat162_raw b{__bfloat16_as_ushort(__float2bfloat16_rn(x)),
                               __bfloat16_as_ushort(__float2bfloat16_rn(y))};
    *out++ = __nv_cvt_float_to_fp4(x, __NV_E2M1, mode);
    *out++ = __nv_cvt_double_to_fp4(y, __NV_E2M1, mode);
    *out++ = __nv_cvt_halfraw_to_fp4({h.x}, __NV_E2M1, mode);
    *out++ = __nv_cvt_bfloat16raw_to_fp4({b.y}, __NV_E2M1, mode);
    *out++ = __nv_cvt_float2_to_fp4x2({x, y}, __NV_E2M1, mode);
    *out++ = __nv_cvt_double2_to_fp4x2({y, x}, __NV_E2M1, mode);
    *out++ = __nv_cvt_halfraw2_to_fp4x2(h, __NV_E2M1, mode);
    *out++ = __nv_cvt_bfloat16raw2_to_fp4x2(b, __NV_E2M1, mode);

    const __nv_fp6_interpretation_t kinds[] = {__NV_E2M3, __NV_E3M2};
    for (auto kind : kinds) {
      *out++ = __nv_cvt_float_to_fp6(x, kind, mode);
      *out++ = __nv_cvt_double_to_fp6(y, kind, mode);
      *out++ = __nv_cvt_halfraw_to_fp6({h.x}, kind, mode);
      *out++ = __nv_cvt_bfloat16raw_to_fp6({b.y}, kind, mode);
      *out++ = __nv_cvt_float2_to_fp6x2({x, y}, kind, mode);
      *out++ = __nv_cvt_double2_to_fp6x2({y, x}, kind, mode);
      *out++ = __nv_cvt_halfraw2_to_fp6x2(h, kind, mode);
      *out++ = __nv_cvt_bfloat16raw2_to_fp6x2(b, kind, mode);
    }
  }
}

#ifdef __CUDACC__
__global__ void capture(const uint32_t* input, uint16_t* output) {
  const unsigned i = threadIdx.x;
  probe(input[i], output + i * columns * rows_per_mode);
}
#endif
}  // namespace

int main() {
  uint16_t out[mode_count * columns * rows_per_mode];
#ifdef __CUDACC__
  uint32_t* input = nullptr;
  uint16_t* output = nullptr;
  if (cudaMalloc(&input, sizeof(modes)) != cudaSuccess ||
      cudaMalloc(&output, sizeof(out)) != cudaSuccess ||
      cudaMemcpy(input, modes, sizeof(modes), cudaMemcpyHostToDevice) != cudaSuccess) return 1;
  capture<<<1, mode_count>>>(input, output);
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpy(out, output, sizeof(out), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaFree(input) != cudaSuccess || cudaFree(output) != cudaSuccess) return 2;
#else
  for (unsigned i = 0; i < mode_count; ++i) probe(modes[i], out + i * columns * rows_per_mode);
#endif
  return std::fwrite(out, 1, sizeof(out), stdout) == sizeof(out) ? 0 : 3;
}
