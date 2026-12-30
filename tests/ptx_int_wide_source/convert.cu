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

struct Row { uint64_t cols[40]; };
static_assert(sizeof(Row) == 320);
constexpr unsigned rows = 65536;

__device__ Row convert(unsigned i) {
  Row out{};
  const uint32_t input = (uint32_t(uint16_t(i * 40503u + 17u)) << 16) | i;
  const uint64_t wide = (uint64_t(i * 0x9e3779b9u) << 32) | input;
  uint32_t v0;
#ifdef MUTANT
  asm volatile("cvt.s32.u8 %0,%1;" : "=r"(v0) : "r"(input));
#else
  asm volatile("cvt.s32.s8 %0,%1;" : "=r"(v0) : "r"(input));
#endif
  out.cols[0] = v0;
  uint32_t v1;
  asm volatile("cvt.s32.u8 %0,%1;" : "=r"(v1) : "r"(input));
  out.cols[1] = v1;
  uint32_t v2;
  asm volatile("cvt.s32.s16 %0,%1;" : "=r"(v2) : "r"(input));
  out.cols[2] = v2;
  uint32_t v3;
  asm volatile("cvt.s32.u16 %0,%1;" : "=r"(v3) : "r"(input));
  out.cols[3] = v3;
  uint32_t v4;
  asm volatile("cvt.u32.s8 %0,%1;" : "=r"(v4) : "r"(input));
  out.cols[4] = v4;
  uint32_t v5;
  asm volatile("cvt.sat.u32.s8 %0,%1;" : "=r"(v5) : "r"(input));
  out.cols[5] = v5;
  uint32_t v6;
  asm volatile("cvt.u32.u8 %0,%1;" : "=r"(v6) : "r"(input));
  out.cols[6] = v6;
  uint32_t v7;
  asm volatile("cvt.u32.s16 %0,%1;" : "=r"(v7) : "r"(input));
  out.cols[7] = v7;
  uint32_t v8;
  asm volatile("cvt.sat.u32.s16 %0,%1;" : "=r"(v8) : "r"(input));
  out.cols[8] = v8;
  uint32_t v9;
  asm volatile("cvt.u32.u16 %0,%1;" : "=r"(v9) : "r"(input));
  out.cols[9] = v9;
  uint64_t v10;
  asm volatile("cvt.s64.s8 %0,%1;" : "=l"(v10) : "r"(input));
  out.cols[10] = v10;
  uint64_t v11;
  asm volatile("cvt.s64.u8 %0,%1;" : "=l"(v11) : "r"(input));
  out.cols[11] = v11;
  uint64_t v12;
  asm volatile("cvt.s64.s16 %0,%1;" : "=l"(v12) : "r"(input));
  out.cols[12] = v12;
  uint64_t v13;
  asm volatile("cvt.s64.u16 %0,%1;" : "=l"(v13) : "r"(input));
  out.cols[13] = v13;
  uint64_t v14;
  asm volatile("cvt.u64.s8 %0,%1;" : "=l"(v14) : "r"(input));
  out.cols[14] = v14;
  uint64_t v15;
  asm volatile("cvt.sat.u64.s8 %0,%1;" : "=l"(v15) : "r"(input));
  out.cols[15] = v15;
  uint64_t v16;
  asm volatile("cvt.u64.u8 %0,%1;" : "=l"(v16) : "r"(input));
  out.cols[16] = v16;
  uint64_t v17;
  asm volatile("cvt.u64.s16 %0,%1;" : "=l"(v17) : "r"(input));
  out.cols[17] = v17;
  uint64_t v18;
  asm volatile("cvt.sat.u64.s16 %0,%1;" : "=l"(v18) : "r"(input));
  out.cols[18] = v18;
  uint64_t v19;
  asm volatile("cvt.u64.u16 %0,%1;" : "=l"(v19) : "r"(input));
  out.cols[19] = v19;
  uint32_t v20;
  asm volatile("cvt.s32.s8 %0,%1;" : "=r"(v20) : "l"(wide));
  out.cols[20] = v20;
  uint32_t v21;
  asm volatile("cvt.s32.u8 %0,%1;" : "=r"(v21) : "l"(wide));
  out.cols[21] = v21;
  uint32_t v22;
  asm volatile("cvt.s32.s16 %0,%1;" : "=r"(v22) : "l"(wide));
  out.cols[22] = v22;
  uint32_t v23;
  asm volatile("cvt.s32.u16 %0,%1;" : "=r"(v23) : "l"(wide));
  out.cols[23] = v23;
  uint32_t v24;
  asm volatile("cvt.u32.s8 %0,%1;" : "=r"(v24) : "l"(wide));
  out.cols[24] = v24;
  uint32_t v25;
  asm volatile("cvt.sat.u32.s8 %0,%1;" : "=r"(v25) : "l"(wide));
  out.cols[25] = v25;
  uint32_t v26;
  asm volatile("cvt.u32.u8 %0,%1;" : "=r"(v26) : "l"(wide));
  out.cols[26] = v26;
  uint32_t v27;
  asm volatile("cvt.u32.s16 %0,%1;" : "=r"(v27) : "l"(wide));
  out.cols[27] = v27;
  uint32_t v28;
  asm volatile("cvt.sat.u32.s16 %0,%1;" : "=r"(v28) : "l"(wide));
  out.cols[28] = v28;
  uint32_t v29;
  asm volatile("cvt.u32.u16 %0,%1;" : "=r"(v29) : "l"(wide));
  out.cols[29] = v29;
  uint64_t v30;
  asm volatile("cvt.s64.s8 %0,%1;" : "=l"(v30) : "l"(wide));
  out.cols[30] = v30;
  uint64_t v31;
  asm volatile("cvt.s64.u8 %0,%1;" : "=l"(v31) : "l"(wide));
  out.cols[31] = v31;
  uint64_t v32;
  asm volatile("cvt.s64.s16 %0,%1;" : "=l"(v32) : "l"(wide));
  out.cols[32] = v32;
  uint64_t v33;
  asm volatile("cvt.s64.u16 %0,%1;" : "=l"(v33) : "l"(wide));
  out.cols[33] = v33;
  uint64_t v34;
  asm volatile("cvt.u64.s8 %0,%1;" : "=l"(v34) : "l"(wide));
  out.cols[34] = v34;
  uint64_t v35;
  asm volatile("cvt.sat.u64.s8 %0,%1;" : "=l"(v35) : "l"(wide));
  out.cols[35] = v35;
  uint64_t v36;
  asm volatile("cvt.u64.u8 %0,%1;" : "=l"(v36) : "l"(wide));
  out.cols[36] = v36;
  uint64_t v37;
  asm volatile("cvt.u64.s16 %0,%1;" : "=l"(v37) : "l"(wide));
  out.cols[37] = v37;
  uint64_t v38;
#ifdef MUTANT
  asm volatile("cvt.u64.s16 %0,%1;" : "=l"(v38) : "l"(wide));
#else
  asm volatile("cvt.sat.u64.s16 %0,%1;" : "=l"(v38) : "l"(wide));
#endif
  out.cols[38] = v38;
  uint64_t v39;
  asm volatile("cvt.u64.u16 %0,%1;" : "=l"(v39) : "l"(wide));
  out.cols[39] = v39;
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
