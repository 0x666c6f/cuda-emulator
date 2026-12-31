// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp8.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>

namespace {
constexpr unsigned mode_count = 8;
constexpr unsigned row_size = 18;
constexpr uint32_t modes[mode_count] = {0, 1, 2, 3, 4, 7, 0x80000000u, 0xffffffffu};

#ifdef __CUDACC__
__host__ __device__
#endif
void probe(uint32_t raw_mode, unsigned char* out) {
  cudaRoundMode mode;
  static_assert(sizeof(mode) == sizeof(raw_mode));
  // Exercise the toolkit's documented fallback using the raw enum representation.
  memcpy(&mode, &raw_mode, sizeof(mode));
  for (auto sat : {__NV_NOSAT, __NV_SATFINITE}) {
    const __nv_bfloat162_raw bf{0x3f81, 0x7f01};
    *out++ = __nv_cvt_float_to_e8m0(1.125f, sat, mode);
    *out++ = __nv_cvt_double_to_e8m0(-1.125, sat, mode);
    *out++ = __nv_cvt_bfloat16raw_to_e8m0({bf.x}, sat, mode);
    const uint16_t packed[] = {
        __nv_cvt_float2_to_e8m0x2({1.125f, 0x1.02p127f}, sat, mode),
        __nv_cvt_double2_to_e8m0x2({-1.125, 0x1.02p127}, sat, mode),
        __nv_cvt_bfloat162raw_to_e8m0x2(bf, sat, mode),
    };
    for (auto word : packed) {
      *out++ = word & 0xffu;
      *out++ = word >> 8;
    }
  }
}

#ifdef __CUDACC__
__global__ void capture(const uint32_t* input, unsigned char* out) {
  const unsigned i = threadIdx.x;
  probe(input[i], out + i * row_size);
}
#endif
}  // namespace

int main() {
  unsigned char out[mode_count * row_size];
#ifdef __CUDACC__
  uint32_t* input = nullptr;
  unsigned char* output = nullptr;
  if (cudaMalloc(&input, sizeof(modes)) != cudaSuccess ||
      cudaMalloc(&output, sizeof(out)) != cudaSuccess ||
      cudaMemcpy(input, modes, sizeof(modes), cudaMemcpyHostToDevice) != cudaSuccess) return 1;
  capture<<<1, mode_count>>>(input, output);
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpy(out, output, sizeof(out), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaFree(input) != cudaSuccess || cudaFree(output) != cudaSuccess) return 2;
#else
  for (unsigned i = 0; i < mode_count; ++i) probe(modes[i], out + i * row_size);
#endif
  return std::fwrite(out, 1, sizeof(out), stdout) == sizeof(out) ? 0 : 3;
}
