// SPDX-License-Identifier: Apache-2.0
// Kernel configuration calls not yet captured: the WithFlags occupancy queries, cudaFuncSetCacheConfig,
// cudaFuncSetSharedMemConfig and every cudaFuncAttribute through cudaFuncSetAttribute, with what
// cudaFuncGetAttributes reads back and what cudaGetLastError keeps.
#include <cuda_runtime.h>
#include <cstdio>

template <int N> __global__ void k(int* p) { p[threadIdx.x] = N; }

static void attrs(const char* what, const void* f) {
  cudaFuncAttributes a;
  const int e = cudaFuncGetAttributes(&a, f);
  printf("%s attributes: error %d, dyn %d, carveout %d, mustset %d, req %d %d %d, policy %d, nonportable %d, update %d, mode %d, cacheCA %d, threads %d\n",
         what, e, a.maxDynamicSharedSizeBytes, a.preferredShmemCarveout, a.clusterDimMustBeSet, a.requiredClusterWidth,
         a.requiredClusterHeight, a.requiredClusterDepth, a.clusterSchedulingPolicyPreference, a.nonPortableClusterSizeAllowed,
         a.deviceNodeUpdateStatus, int(a.sharedMemoryMode), a.cacheModeCA, a.maxThreadsPerBlock);
}
#define LAST(what, call) do { const int e_ = int(call); const int l_ = int(cudaGetLastError()); printf("%s: error %d, last %d\n", what, e_, l_); } while (0)

int main() {
  cudaFree(nullptr);
  char line[160];
  // 1. WithFlags occupancy queries
  for (unsigned flags : {0u, 1u, 2u, 3u, 0x80000000u}) {
    for (int t : {0, 1, 32, 256, 1024, 1025}) for (size_t b : {size_t(0), size_t(1000), size_t(49152), size_t(49153)}) {
      int n = -5; const int e = cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&n, k<0>, t, b, flags); const int l = cudaGetLastError();
      printf("activeflags %u %d %zu: %d, error %d, last %d\n", flags, t, b, n, e, l);
    }
    for (size_t b : {size_t(0), size_t(1000), size_t(49152), size_t(49153)}) for (int limit : {-3, 0, 1, 100, 1024, 5000}) {
      int size = -5, grid = -5; const int e = cudaOccupancyMaxPotentialBlockSizeWithFlags(&grid, &size, k<0>, b, limit, flags); const int l = cudaGetLastError();
      printf("potentialflags %u %zu %d: %d %d, error %d, last %d\n", flags, b, limit, size, grid, e, l);
    }
    for (int step : {0, 10, 100}) for (int limit : {0, 300}) {
      int size = -5, grid = -5;
      const int e = cudaOccupancyMaxPotentialBlockSizeVariableSMemWithFlags(&grid, &size, k<0>, [=](int b) -> size_t { return size_t(b) * step; }, limit, flags);
      const int l = cudaGetLastError();
      printf("variableflags %u %d %d: %d %d, error %d, last %d\n", flags, step, limit, size, grid, e, l);
    }
  }
  { int n, g; size_t none = 0;
    LAST("activeflags null", cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags((int*)nullptr, k<0>, 32, 0, 0));
    LAST("potentialflags null block", cudaOccupancyMaxPotentialBlockSizeWithFlags(&g, (int*)nullptr, k<0>, 0, 0, 0));
    LAST("potentialflags null grid", cudaOccupancyMaxPotentialBlockSizeWithFlags((int*)nullptr, &n, k<0>, 0, 0, 0));
    LAST("potentialflags flags 2", cudaOccupancyMaxPotentialBlockSizeWithFlags(&g, &n, k<0>, 0, 0, 2));
    }
  // 2. cache config
  for (int c : {0, 1, 2, 3, 4, -1}) {
    snprintf(line, sizeof line, "cache %d", c); LAST(line, cudaFuncSetCacheConfig(k<1>, cudaFuncCache(c)));
  }
  attrs("after cache", (const void*)k<1>);
  LAST("cache null", cudaFuncSetCacheConfig((const void*)nullptr, cudaFuncCachePreferShared));
  LAST("cache not a kernel", cudaFuncSetCacheConfig((const void*)&attrs, cudaFuncCachePreferShared));
  // 3. shared memory config (deprecated)
  for (int c : {0, 1, 2, 3, -1}) {
    snprintf(line, sizeof line, "sharedcfg %d", c); LAST(line, cudaFuncSetSharedMemConfig(k<2>, cudaSharedMemConfig(c)));
  }
  attrs("after sharedcfg", (const void*)k<2>);
  LAST("sharedcfg null", cudaFuncSetSharedMemConfig((const void*)nullptr, cudaSharedMemBankSizeFourByte));
  LAST("sharedcfg not a kernel", cudaFuncSetSharedMemConfig((const void*)&attrs, cudaSharedMemBankSizeFourByte));
  // 4. every attribute, on its own kernel, values in this order
  const int values[] = {-2, -1, 0, 1, 2, 3, 8, 50, 100, 101, 1024, 49152, 101376, 101377};
  const void* fs[] = {(const void*)k<8>, (const void*)k<9>, (const void*)k<10>, (const void*)k<11>, (const void*)k<12>,
                      (const void*)k<13>, (const void*)k<14>, (const void*)k<15>, (const void*)k<16>, (const void*)k<17>};
  for (int id = 8; id <= 17; ++id) {
    snprintf(line, sizeof line, "attribute %d initial", id); attrs(line, fs[id - 8]);
    for (int v : values) {
      snprintf(line, sizeof line, "set %d %d", id, v); LAST(line, cudaFuncSetAttribute(fs[id - 8], cudaFuncAttribute(id), v));
      snprintf(line, sizeof line, "set %d %d", id, v); attrs(line, fs[id - 8]);
    }
  }
  LAST("set null", cudaFuncSetAttribute((const void*)nullptr, cudaFuncAttributePreferredSharedMemoryCarveout, 50));
  LAST("set not a kernel", cudaFuncSetAttribute((const void*)&attrs, cudaFuncAttributePreferredSharedMemoryCarveout, 50));
  // 5. a failed query, then each setter: does a success clear the last error?
  int z = 0;
  const auto fail = [&] { cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&z, k<3>, 0, 0, 0); };
  fail(); LAST("then cache", cudaFuncSetCacheConfig(k<3>, cudaFuncCachePreferL1));
  fail(); LAST("then sharedcfg", cudaFuncSetSharedMemConfig(k<3>, cudaSharedMemBankSizeDefault));
  fail(); LAST("then carveout", cudaFuncSetAttribute(k<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 25));
  fail(); LAST("then activeflags", cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&z, k<3>, 32, 0, 1));
  fail(); { int g, s; LAST("then potentialflags", cudaOccupancyMaxPotentialBlockSizeWithFlags(&g, &s, k<3>, 0, 0, 1)); }
  // 6. a launch after the settings still runs
  int* d = nullptr; cudaMalloc(&d, 4096);
  k<16><<<1, 32>>>(d); LAST("launch after attributes", cudaDeviceSynchronize());
  k<1><<<1, 32>>>(d); LAST("launch after cache", cudaDeviceSynchronize());
  int h[32]; cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost); printf("launch values %d %d\n", h[0], h[31]);
  cudaFree(d);
}
