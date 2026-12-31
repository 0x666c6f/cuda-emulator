// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp4.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {
constexpr unsigned word_count = 8;

#ifdef __CUDACC__
__host__ __device__
#endif
void convert(uint8_t* out) {
  // Exact positive 5.0 tie beside the negative value immediately smaller in magnitude.
  const uint32_t bits[][2] = {
      {0x40a00000u, 0xc09fffffu},
      {0xc09fffffu, 0x40a00000u},
  };
  const cudaRoundMode modes[] = {cudaRoundNearest, cudaRoundZero, cudaRoundPosInf, cudaRoundMinInf};
  for (auto mode : modes) {
    for (const auto& pair : bits) {
      float2 values;
      memcpy(&values.x, &pair[0], sizeof(float));
      memcpy(&values.y, &pair[1], sizeof(float));
      *out++ = __nv_cvt_float2_to_fp4x2(values, __NV_E2M1, mode);
    }
  }
}

#ifdef __CUDACC__
__global__ void capture(uint8_t* out) { convert(out); }
#endif
}  // namespace

int main() {
  uint8_t words[word_count];
#ifdef __CUDACC__
  uint8_t* device_words = nullptr;
  if (cudaMalloc(&device_words, sizeof(words)) != cudaSuccess) return 1;
  capture<<<1, 1>>>(device_words);
  if (cudaGetLastError() != cudaSuccess ||
      cudaMemcpy(words, device_words, sizeof(words), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaFree(device_words) != cudaSuccess) return 2;
#else
  convert(words);
#endif
  for (uint8_t word : words) std::printf("%02x\n", unsigned(word));
}
