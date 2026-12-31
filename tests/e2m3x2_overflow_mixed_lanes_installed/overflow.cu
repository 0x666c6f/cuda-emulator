// SPDX-License-Identifier: Apache-2.0
#include <cuda_fp6.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {
constexpr unsigned word_count = 16;

#ifdef __CUDACC__
__host__ __device__
#endif
void convert(uint16_t* out) {
  // Pair the first power of two above E2M3's finite range with
  // the largest finite value of the opposite sign.
  const uint32_t bits[][2] = {
      {0x41000000u, 0xc0f00000u},
      {0xc0f00000u, 0x41000000u},
      {0x40f00000u, 0xc1000000u},
      {0xc1000000u, 0x40f00000u},
  };
  const cudaRoundMode modes[] = {cudaRoundNearest, cudaRoundZero, cudaRoundPosInf, cudaRoundMinInf};
  for (auto mode : modes) {
    for (const auto& pair : bits) {
      float2 values;
      memcpy(&values.x, &pair[0], sizeof(float));
      memcpy(&values.y, &pair[1], sizeof(float));
      *out++ = __nv_cvt_float2_to_fp6x2(values, __NV_E2M3, mode);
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
