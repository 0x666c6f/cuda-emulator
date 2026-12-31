// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp8.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {
constexpr unsigned word_count = 8;

#ifdef __CUDACC__
__host__ __device__
#endif
void convert(uint16_t* out) {
  // Immediate FP32 neighbors on opposite sides of the 61440 overflow midpoint in magnitude.
  const uint32_t bits[][2] = {
      {0x476fffffu, 0xc7700001u},
      {0xc7700001u, 0x476fffffu},
      {0x47700001u, 0xc76fffffu},
      {0xc76fffffu, 0x47700001u},
  };
  const __nv_saturation_t saturations[] = {__NV_NOSAT, __NV_SATFINITE};
  for (auto sat : saturations) {
    for (const auto& pair : bits) {
      float2 values;
      memcpy(&values.x, &pair[0], sizeof(float));
      memcpy(&values.y, &pair[1], sizeof(float));
      *out++ = __nv_cvt_float2_to_fp8x2(values, sat, __NV_E5M2);
    }
  }
}

#ifdef __CUDACC__
__global__ void capture(uint16_t* out) { convert(out); }
#endif
}  // namespace

int main() {
  uint16_t words[word_count];
#ifdef __CUDACC__
  uint16_t* device_words = nullptr;
  if (cudaMalloc(&device_words, sizeof(words)) != cudaSuccess) return 1;
  capture<<<1, 1>>>(device_words);
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpy(words, device_words, sizeof(words), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaFree(device_words) != cudaSuccess) return 2;
#else
  convert(words);
#endif
  for (uint16_t word : words) std::printf("%04x\n", unsigned(word));
}
