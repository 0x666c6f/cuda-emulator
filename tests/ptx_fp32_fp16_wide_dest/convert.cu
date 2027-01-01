// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif

struct Row { uint64_t cols[24]; };
static_assert(sizeof(Row) == 192);
constexpr unsigned rows = 65536;

__device__ uint32_t input(unsigned i) {
  const uint32_t sign = (i & 1u) << 31;
  const uint32_t n = i >> 4;
  switch ((i >> 1) & 7) {
    case 0: return sign | ((n * 104729u) & 0x7fffffu);
    case 1: return (sign | 0x00800000u) + n - 2048u;
    case 2: return (sign | 0x33800000u) + n - 2048u;
    case 3: return (sign | 0x387fe000u) + n - 2048u;
    case 4: return (sign | 0x477ff000u) + n - 2048u;
    case 5: return sign | 0x7f800000u | ((n * 262147u) & 0x7fffffu);
    case 6: return sign | ((n * 0x85ebca6bu) & 0x7fffffffu);
    default: return (sign | 0x3f800000u) + n - 2048u;
  }
}

__device__ Row convert(unsigned i) {
  Row out{};
  const uint32_t word = input(i);
  float x;
  memcpy(&x, &word, sizeof(x));
  uint32_t v0;
  asm volatile("cvt.rn.f16.f32 %0,%1;" : "=r"(v0) : "f"(x));
  out.cols[0] = v0;
  uint32_t v1;
#ifdef MUTANT
  asm volatile("cvt.rn.f16.f32 %0,%1;" : "=r"(v1) : "f"(x));
#else
  asm volatile("cvt.rn.sat.f16.f32 %0,%1;" : "=r"(v1) : "f"(x));
#endif
  out.cols[1] = v1;
  uint32_t v2;
  asm volatile("cvt.rn.relu.f16.f32 %0,%1;" : "=r"(v2) : "f"(x));
  out.cols[2] = v2;
  uint32_t v3;
  asm volatile("cvt.rn.satfinite.f16.f32 %0,%1;" : "=r"(v3) : "f"(x));
  out.cols[3] = v3;
  uint32_t v4;
  asm volatile("cvt.rz.f16.f32 %0,%1;" : "=r"(v4) : "f"(x));
  out.cols[4] = v4;
  uint32_t v5;
  asm volatile("cvt.rz.sat.f16.f32 %0,%1;" : "=r"(v5) : "f"(x));
  out.cols[5] = v5;
  uint32_t v6;
  asm volatile("cvt.rz.relu.f16.f32 %0,%1;" : "=r"(v6) : "f"(x));
  out.cols[6] = v6;
  uint32_t v7;
  asm volatile("cvt.rz.satfinite.f16.f32 %0,%1;" : "=r"(v7) : "f"(x));
  out.cols[7] = v7;
  uint32_t v8;
  asm volatile("cvt.rm.f16.f32 %0,%1;" : "=r"(v8) : "f"(x));
  out.cols[8] = v8;
  uint32_t v9;
  asm volatile("cvt.rm.sat.f16.f32 %0,%1;" : "=r"(v9) : "f"(x));
  out.cols[9] = v9;
  uint32_t v10;
  asm volatile("cvt.rp.f16.f32 %0,%1;" : "=r"(v10) : "f"(x));
  out.cols[10] = v10;
  uint32_t v11;
  asm volatile("cvt.rp.sat.f16.f32 %0,%1;" : "=r"(v11) : "f"(x));
  out.cols[11] = v11;
  uint64_t v12;
  asm volatile("cvt.rn.f16.f32 %0,%1;" : "=l"(v12) : "f"(x));
  out.cols[12] = v12;
  uint64_t v13;
  asm volatile("cvt.rn.sat.f16.f32 %0,%1;" : "=l"(v13) : "f"(x));
  out.cols[13] = v13;
  uint64_t v14;
  asm volatile("cvt.rn.relu.f16.f32 %0,%1;" : "=l"(v14) : "f"(x));
  out.cols[14] = v14;
  uint64_t v15;
  asm volatile("cvt.rn.satfinite.f16.f32 %0,%1;" : "=l"(v15) : "f"(x));
  out.cols[15] = v15;
  uint64_t v16;
  asm volatile("cvt.rz.f16.f32 %0,%1;" : "=l"(v16) : "f"(x));
  out.cols[16] = v16;
  uint64_t v17;
  asm volatile("cvt.rz.sat.f16.f32 %0,%1;" : "=l"(v17) : "f"(x));
  out.cols[17] = v17;
  uint64_t v18;
  asm volatile("cvt.rz.relu.f16.f32 %0,%1;" : "=l"(v18) : "f"(x));
  out.cols[18] = v18;
  uint64_t v19;
#ifdef MUTANT
  asm volatile("cvt.rz.f16.f32 %0,%1;" : "=l"(v19) : "f"(x));
#else
  asm volatile("cvt.rz.satfinite.f16.f32 %0,%1;" : "=l"(v19) : "f"(x));
#endif
  out.cols[19] = v19;
  uint64_t v20;
  asm volatile("cvt.rm.f16.f32 %0,%1;" : "=l"(v20) : "f"(x));
  out.cols[20] = v20;
  uint64_t v21;
  asm volatile("cvt.rm.sat.f16.f32 %0,%1;" : "=l"(v21) : "f"(x));
  out.cols[21] = v21;
  uint64_t v22;
  asm volatile("cvt.rp.f16.f32 %0,%1;" : "=l"(v22) : "f"(x));
  out.cols[22] = v22;
  uint64_t v23;
  asm volatile("cvt.rp.sat.f16.f32 %0,%1;" : "=l"(v23) : "f"(x));
  out.cols[23] = v23;
  return out;
}

#ifdef __CUDACC__
__global__ void panel(Row* out) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  out[i] = convert(i);
}

static void check(cudaError_t result) {
  if (result != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(result));
    std::exit(2);
  }
}
#endif

int main() {
  std::vector<Row> out(rows);
#ifdef __CUDACC__
  cudaDeviceProp property{};
  check(cudaGetDeviceProperties(&property, 0));
  printf("%s sm_%d%d runtime %d\n", property.name, property.major, property.minor, CUDART_VERSION);
  if (!strstr(property.name, "GB10") || property.major != 12 || property.minor != 1) return 4;
  Row* device;
  check(cudaMalloc(&device, out.size() * sizeof(Row)));
  panel<<<rows / 128, 128>>>(device);
  check(cudaGetLastError());
  check(cudaMemcpy(out.data(), device, out.size() * sizeof(Row), cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#else
  for (unsigned i = 0; i < rows; ++i) out[i] = convert(i);
#endif
  auto* file = fopen("pairs.bin", "wb");
  if (!file || fwrite(out.data(), sizeof(Row), out.size(), file) != out.size() || fclose(file))
    return 3;
}
