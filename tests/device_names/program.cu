// SPDX-License-Identifier: Apache-2.0
// What the runtime says about a kernel and how much of it runs at once. The same source for nvcc on a GB10 and for the emulator. README.md has the commands
#include <cuda_runtime.h>
#include <cstdio>

__global__ void small(int* p) { p[threadIdx.x] = 1; }
__global__ void other(int* p) { p[threadIdx.x] = 2; }

int main() {
  const size_t bytes[] = {0, 1, 1000, 1024, 3243, 3244, 4096, 6000, 12000, 16384, 24576, 32768, 40000, 49152, 49153}; const int threads[] = {-1, 0, 1, 31, 32, 33, 64, 96, 100, 128, 256, 333, 512, 700, 768, 1024, 1025};
  const auto all = [&](const char* what) {
    for (size_t b : bytes) for (int t : threads) { int n = -5; const int e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, small, t, b); printf("%s active %zu %d: %d, error %d\n", what, b, t, n, e); }
    for (size_t b : bytes) for (int limit : {-3, 0, 1, 31, 32, 100, 256, 700, 1000, 1024, 5000}) { int size = -5, grid = -5; const int e = cudaOccupancyMaxPotentialBlockSize(&grid, &size, small, b, limit); printf("%s potential %zu %d: %d %d, error %d\n", what, b, limit, size, grid, e); }
    for (int blocks : {-1, 0, 1, 2, 3, 5, 7, 8, 11, 12, 16, 23, 24, 25}) for (int t : {0, 1, 32, 64, 65, 96, 256, 500, 1024, 1025}) { size_t s = 5; const int e = cudaOccupancyAvailableDynamicSMemPerBlock(&s, small, blocks, t); printf("%s available %d %d: %zu, error %d\n", what, blocks, t, e ? 0 : s, e); }
  };
  all("49152");
  for (int step : {1, 10, 100, 150}) for (int limit : {0, 300}) { int size = -5, grid = -5; const int e = cudaOccupancyMaxPotentialBlockSizeVariableSMem(&grid, &size, small, [=](dim3 b) -> size_t { return b.x * b.y * b.z * step; }, limit); printf("variable %d %d: %d %d, error %d\n", step, limit, size, grid, e); }
  cudaFuncAttributes a, b;
  for (int v : {60000, 101376, 101377, 1000, 0, -1}) {
    const int e = cudaFuncSetAttribute(small, cudaFuncAttributeMaxDynamicSharedMemorySize, v), last = cudaGetLastError(); cudaFuncGetAttributes(&a, small); cudaFuncGetAttributes(&b, other);
    printf("set %d: error %d, last %d, now %d, the other %d, threads %d, versions %d %d, carveout %d\n", v, e, last, a.maxDynamicSharedSizeBytes, b.maxDynamicSharedSizeBytes, a.maxThreadsPerBlock, a.ptxVersion, a.binaryVersion, a.preferredShmemCarveout);
    if (v == 101376) for (size_t s : {50000, 60000, 101376, 101377}) { int n = -5; const int f = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, small, 32, s); printf("active with %zu: %d, error %d\n", s, n, f); }
    if (v == 1000) all("1000");
  }
  int none = 0; size_t some; int* const null = nullptr;  // which errors cudaGetLastError() hears of
  const auto last = [](const char* what, cudaError_t e) { const int kept = cudaGetLastError(); printf("%s: %d, last %d\n", what, int(e), kept); };
  last("active null", cudaOccupancyMaxActiveBlocksPerMultiprocessor(null, small, 32, 0)); last("active 0", cudaOccupancyMaxActiveBlocksPerMultiprocessor(&none, small, 0, 0));
  last("potential null", cudaOccupancyMaxPotentialBlockSize(&none, null, small)); last("potential null grid", cudaOccupancyMaxPotentialBlockSize(null, &none, small));
  last("available 0", cudaOccupancyAvailableDynamicSMemPerBlock(&some, small, 0, 32)); last("available 25", cudaOccupancyAvailableDynamicSMemPerBlock(&some, small, 25, 32));
  last("available 1025", cudaOccupancyAvailableDynamicSMemPerBlock(&some, small, 1, 1025)); last("set other", cudaFuncSetAttribute(small, cudaFuncAttribute(77), 1));
  const auto fail = [&] { cudaOccupancyMaxActiveBlocksPerMultiprocessor(&none, small, 0, 0); }; int two;  // and which calls make it forget one
  fail(); last("then active", cudaOccupancyMaxActiveBlocksPerMultiprocessor(&none, small, 32, 0)); fail(); last("then potential", cudaOccupancyMaxPotentialBlockSize(&none, &two, small)); fail(); last("then available", cudaOccupancyAvailableDynamicSMemPerBlock(&some, small, 1, 32));
  fail(); last("then attributes", cudaFuncGetAttributes(&a, small)); fail(); last("then set", cudaFuncSetAttribute(small, cudaFuncAttributeMaxDynamicSharedMemorySize, 50000)); fail(); last("then a device attribute", cudaDeviceGetAttribute(&none, cudaDevAttrWarpSize, 0));
  cudaDeviceProp p; printf("wrong device %d", int(cudaGetDeviceProperties(&p, 1))); printf(" %d", int(cudaGetLastError())); printf(" %d\n", int(cudaGetLastError()));
  printf("wrong attribute %d", int(cudaDeviceGetAttribute(&none, cudaDeviceAttr(200), 0))); printf(" %d", int(cudaGetLastError())); printf(" %d\n", int(cudaDeviceGetAttribute(&none, cudaDevAttrWarpSize, -1)));
}
