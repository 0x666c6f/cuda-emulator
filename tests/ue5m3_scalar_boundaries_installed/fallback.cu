// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp8.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {
constexpr uint32_t modes[] = {0, 1, 2, 3, 4, 7, 0x80000000u, 0xffffffffu};
constexpr unsigned mode_count = sizeof(modes) / sizeof(modes[0]);
constexpr unsigned columns = 16;
constexpr unsigned rows_per_mode = 3;

#ifdef __CUDACC__
__host__ __device__
#endif
void probe(uint32_t raw_mode, uint16_t* out) {
  // CUDA 13.5.1 defines a fallback in its implementation for these raw mode codes.
  cudaRoundMode mode;
  static_assert(sizeof(mode) == sizeof(raw_mode));
  memcpy(&mode, &raw_mode, sizeof(mode));

  const float inputs[] = {1.0625f, 1.09375f, 2.0f};
  const __nv_saturation_t saturations[] = {__NV_NOSAT, __NV_SATFINITE};
  for (float x : inputs) {
    // All four source types use exact values. Half supplies infinity at its
    // narrower range, while BF16 and the wider types supply a finite overflow.
    const float y = x == 2.0f ? -131072.0f : -x;
    const __half2_raw h{__half_as_ushort(__float2half_rn(x)), __half_as_ushort(__float2half_rn(y))};
    const __nv_bfloat162_raw b{__bfloat16_as_ushort(__float2bfloat16_rn(x)),
                               __bfloat16_as_ushort(__float2bfloat16_rn(y))};
    for (auto sat : saturations) {
      *out++ = __nv_cvt_float_to_ue5m3(x, sat, mode);
      *out++ = __nv_cvt_double_to_ue5m3(y, sat, mode);
      *out++ = __nv_cvt_halfraw_to_ue5m3({h.x}, sat, mode);
      *out++ = __nv_cvt_bfloat16raw_to_ue5m3({b.y}, sat, mode);
      *out++ = __nv_cvt_float2_to_ue5m3x2({x, y}, sat, mode);
      *out++ = __nv_cvt_double2_to_ue5m3x2({y, x}, sat, mode);
      *out++ = __nv_cvt_half2raw_to_ue5m3x2(h, sat, mode);
      *out++ = __nv_cvt_bfloat162raw_to_ue5m3x2(b, sat, mode);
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
