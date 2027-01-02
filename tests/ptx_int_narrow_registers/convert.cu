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

struct Row { uint64_t cols[32]; };
static_assert(sizeof(Row) == 256);
constexpr unsigned rows = 65536;

__device__ Row convert(unsigned i) {
  Row out{};
  const uint32_t boundary[] = {0, 1, 127, 128, 255, 256, 32767, 32768, 65535, 65536,
                              0x7fffffffu, 0x80000000u, 0xffffffffu};
  const uint32_t input = i < 13 ? boundary[i] : i < 32768 ? uint32_t(int(i) - 16384)
                                                         : i * 0x9e3779b9u;
  uint32_t v0;
#ifdef MUTANT
  asm volatile("cvt.u8.s32 %0,%1;" : "=r"(v0) : "r"(input));
#else
  asm volatile("cvt.s8.s32 %0,%1;" : "=r"(v0) : "r"(input));
#endif
  out.cols[0] = v0;
  uint32_t v1;
  asm volatile("cvt.sat.s8.s32 %0,%1;" : "=r"(v1) : "r"(input));
  out.cols[1] = v1;
  uint32_t v2;
  asm volatile("cvt.s8.u32 %0,%1;" : "=r"(v2) : "r"(input));
  out.cols[2] = v2;
  uint32_t v3;
  asm volatile("cvt.sat.s8.u32 %0,%1;" : "=r"(v3) : "r"(input));
  out.cols[3] = v3;
  uint32_t v4;
  asm volatile("cvt.u8.s32 %0,%1;" : "=r"(v4) : "r"(input));
  out.cols[4] = v4;
  uint32_t v5;
  asm volatile("cvt.sat.u8.s32 %0,%1;" : "=r"(v5) : "r"(input));
  out.cols[5] = v5;
  uint32_t v6;
  asm volatile("cvt.u8.u32 %0,%1;" : "=r"(v6) : "r"(input));
  out.cols[6] = v6;
  uint32_t v7;
  asm volatile("cvt.sat.u8.u32 %0,%1;" : "=r"(v7) : "r"(input));
  out.cols[7] = v7;
  uint32_t v8;
  asm volatile("cvt.s16.s32 %0,%1;" : "=r"(v8) : "r"(input));
  out.cols[8] = v8;
  uint32_t v9;
  asm volatile("cvt.sat.s16.s32 %0,%1;" : "=r"(v9) : "r"(input));
  out.cols[9] = v9;
  uint32_t v10;
  asm volatile("cvt.s16.u32 %0,%1;" : "=r"(v10) : "r"(input));
  out.cols[10] = v10;
  uint32_t v11;
  asm volatile("cvt.sat.s16.u32 %0,%1;" : "=r"(v11) : "r"(input));
  out.cols[11] = v11;
  uint32_t v12;
  asm volatile("cvt.u16.s32 %0,%1;" : "=r"(v12) : "r"(input));
  out.cols[12] = v12;
  uint32_t v13;
  asm volatile("cvt.sat.u16.s32 %0,%1;" : "=r"(v13) : "r"(input));
  out.cols[13] = v13;
  uint32_t v14;
  asm volatile("cvt.u16.u32 %0,%1;" : "=r"(v14) : "r"(input));
  out.cols[14] = v14;
  uint32_t v15;
  asm volatile("cvt.sat.u16.u32 %0,%1;" : "=r"(v15) : "r"(input));
  out.cols[15] = v15;
  uint64_t v16;
  asm volatile("cvt.s8.s32 %0,%1;" : "=l"(v16) : "r"(input));
  out.cols[16] = v16;
  uint64_t v17;
  asm volatile("cvt.sat.s8.s32 %0,%1;" : "=l"(v17) : "r"(input));
  out.cols[17] = v17;
  uint64_t v18;
  asm volatile("cvt.s8.u32 %0,%1;" : "=l"(v18) : "r"(input));
  out.cols[18] = v18;
  uint64_t v19;
  asm volatile("cvt.sat.s8.u32 %0,%1;" : "=l"(v19) : "r"(input));
  out.cols[19] = v19;
  uint64_t v20;
  asm volatile("cvt.u8.s32 %0,%1;" : "=l"(v20) : "r"(input));
  out.cols[20] = v20;
  uint64_t v21;
  asm volatile("cvt.sat.u8.s32 %0,%1;" : "=l"(v21) : "r"(input));
  out.cols[21] = v21;
  uint64_t v22;
  asm volatile("cvt.u8.u32 %0,%1;" : "=l"(v22) : "r"(input));
  out.cols[22] = v22;
  uint64_t v23;
  asm volatile("cvt.sat.u8.u32 %0,%1;" : "=l"(v23) : "r"(input));
  out.cols[23] = v23;
  uint64_t v24;
  asm volatile("cvt.s16.s32 %0,%1;" : "=l"(v24) : "r"(input));
  out.cols[24] = v24;
  uint64_t v25;
  asm volatile("cvt.sat.s16.s32 %0,%1;" : "=l"(v25) : "r"(input));
  out.cols[25] = v25;
  uint64_t v26;
  asm volatile("cvt.s16.u32 %0,%1;" : "=l"(v26) : "r"(input));
  out.cols[26] = v26;
  uint64_t v27;
  asm volatile("cvt.sat.s16.u32 %0,%1;" : "=l"(v27) : "r"(input));
  out.cols[27] = v27;
  uint64_t v28;
  asm volatile("cvt.u16.s32 %0,%1;" : "=l"(v28) : "r"(input));
  out.cols[28] = v28;
  uint64_t v29;
  asm volatile("cvt.sat.u16.s32 %0,%1;" : "=l"(v29) : "r"(input));
  out.cols[29] = v29;
  uint64_t v30;
  asm volatile("cvt.u16.u32 %0,%1;" : "=l"(v30) : "r"(input));
  out.cols[30] = v30;
  uint64_t v31;
#ifdef MUTANT
  asm volatile("cvt.u16.u32 %0,%1;" : "=l"(v31) : "r"(input));
#else
  asm volatile("cvt.sat.u16.u32 %0,%1;" : "=l"(v31) : "r"(input));
#endif
  out.cols[31] = v31;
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
