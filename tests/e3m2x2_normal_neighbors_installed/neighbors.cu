// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp6.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {
constexpr unsigned word_count = 12;

#ifdef __CUDACC__
__host__ __device__
#endif
void convert(uint16_t* out) {
  // Immediate FP32 neighbors of 0.21875, on each side in magnitude.
  const uint32_t bits[][2] = {
      {0xbe600001u, 0x3e5fffffu},
      {0x3e600001u, 0xbe5fffffu},
      {0xbe5fffffu, 0x3e600001u},
  };
  const cudaRoundMode modes[] = {cudaRoundNearest, cudaRoundZero, cudaRoundPosInf, cudaRoundMinInf};
  for (auto mode : modes) {
    for (const auto& pair : bits) {
      float2 values;
      memcpy(&values.x, &pair[0], sizeof(float));
      memcpy(&values.y, &pair[1], sizeof(float));
      *out++ = __nv_cvt_float2_to_fp6x2(values, __NV_E3M2, mode);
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
