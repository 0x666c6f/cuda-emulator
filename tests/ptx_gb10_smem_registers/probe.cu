// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif

struct Row {
  uint32_t requested, static_bytes, total, aggregate, nsmid, total_b, aggregate_b, nsmid_b;
};
static_assert(sizeof(Row) == 32);

template <unsigned N> __global__ void query(Row* rows, unsigned index,
                                             uint32_t bytes, uint32_t fixed) {
#ifdef __CUDACC__
  if constexpr (N) {
    __shared__ __align__(16) volatile unsigned char storage[N];
    storage[bytes % N] = 3;
  }
#endif
  Row r{bytes, fixed};
  asm volatile("mov.u32 %0, %%total_smem_size;" : "=r"(r.total));
  asm volatile("mov.u32 %0, %%aggr_smem_size;" : "=r"(r.aggregate));
  asm volatile("mov.u32 %0, %%nsmid;" : "=r"(r.nsmid));
  asm volatile("mov.b32 %0, %%total_smem_size;" : "=r"(r.total_b));
  asm volatile("mov.b32 %0, %%aggr_smem_size;" : "=r"(r.aggregate_b));
  asm volatile("mov.b32 %0, %%nsmid;" : "=r"(r.nsmid_b));
#ifdef MUTANT
  r.total = bytes + fixed;
  r.aggregate = r.total_b + 1024;
  r.nsmid = 47;
#endif
  rows[index] = r;
}

constexpr unsigned per_kernel = 1024;
constexpr unsigned row_count = 3 * per_kernel;
#ifdef __CUDACC__
static void check(cudaError_t result) {
  if (result != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(result));
    std::exit(2);
  }
}
#endif

template <unsigned N> void capture(Row* rows, unsigned offset) {
#ifdef __CUDACC__
  cudaFuncAttributes attrs{};
  check(cudaFuncGetAttributes(&attrs, query<N>));
  const uint32_t fixed = attrs.sharedSizeBytes;
  check(cudaFuncSetAttribute(query<N>, cudaFuncAttributeMaxDynamicSharedMemorySize, 101376 - fixed));
#else
  const uint32_t fixed = N;
#endif
  const uint32_t bound = 101376 - fixed;
  for (unsigned i = 0; i < per_kernel; ++i) {
    const uint32_t bytes = i < 256 ? i : i < 512 ? bound - (i - 256) : (i * 1789) % bound;
#ifdef __CUDACC__
    query<N><<<1, 1, bytes>>>(rows, offset + i, bytes, fixed);
    check(cudaGetLastError());
#else
    emu::ptx::run_grid_with_static_shared(dim3(1), dim3(1), bytes, fixed,
        [&] { query<N>(rows, offset + i, bytes, fixed); });
#endif
  }
}

int main(int argc, char** argv) {
  Row host[row_count]{};
  Row* device = host;
#ifdef __CUDACC__
  cudaDeviceProp property{};
  check(cudaGetDeviceProperties(&property, 0));
  if (property.major != 12 || property.minor != 1 || !strstr(property.name, "GB10")) return 5;
  check(cudaMalloc(&device, sizeof(host)));
#else
  alignas(128) static unsigned char shared[110000];
  emu::shared_region(shared, sizeof(shared));
  if (argc > 1) {
    if (!std::strcmp(argv[1], "missing"))
      emu::run_grid(dim3(1), dim3(1), 0, [&] { query<0>(host, 0, 0, 0); });
    if (!std::strcmp(argv[1], "limit"))
      emu::ptx::run_grid_with_static_shared(dim3(1), dim3(1), 101376, 1, [] {});
    return 7;
  }
#endif
  capture<0>(device, 0);
  capture<3>(device, per_kernel);
  capture<129>(device, 2 * per_kernel);
#ifdef __CUDACC__
  check(cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost));
  check(cudaFree(device));
#endif
  FILE* output = fopen("pairs.bin", "wb");
  if (!output || fwrite(host, sizeof(host), 1, output) != 1 || fclose(output)) return 3;
}
