// SPDX-License-Identifier: Apache-2.0
// Sections 2 to 6 of program.cu against the installed emulator, line for line. --wrong passes each value one higher, and attributes 16 and 17
// as the one below them: the check must see it in every section.
#include <cuda_runtime.h>
#include <launch_ex.h>
#include <last_error.h>  // cudaGetLastError, which the installed C API does not export yet

#include <cstdio>
#include <cstring>

template <int N> void k(int* p) { p[emu::B.cur->tid.x] = N; }

static void attrs(const char* what, const void* f) {
  cudaFuncAttributes a;
  const int e = cudaFuncGetAttributes(&a, f);
  printf("%s attributes: error %d, dyn %d, carveout %d, mustset %d, req %d %d %d, policy %d, nonportable %d, update %d, mode %d, cacheCA %d, threads %d\n",
         what, e, a.maxDynamicSharedSizeBytes, a.preferredShmemCarveout, a.clusterDimMustBeSet, a.requiredClusterWidth,
         a.requiredClusterHeight, a.requiredClusterDepth, a.clusterSchedulingPolicyPreference, a.nonPortableClusterSizeAllowed,
         a.deviceNodeUpdateStatus, int(a.sharedMemoryMode), a.cacheModeCA, a.maxThreadsPerBlock);
}
#define LAST(what, call) do { const int e_ = int(call); const int l_ = int(cudaGetLastError()); printf("%s: error %d, last %d\n", what, e_, l_); } while (0)

int main(int argc, char** argv) {
  const int wrong = argc > 1 && !std::strcmp(argv[1], "--wrong") ? 1 : 0;
  // The kernels are the host entries that a launch finds, as a program compiled for the emulator has them.
  const auto b1 = emu::bind_basic_launch(&k<1>), b2 = emu::bind_basic_launch(&k<2>), b3 = emu::bind_basic_launch(&k<3>);
  const auto b8 = emu::bind_basic_launch(&k<8>), b9 = emu::bind_basic_launch(&k<9>), b10 = emu::bind_basic_launch(&k<10>);
  const auto b11 = emu::bind_basic_launch(&k<11>), b12 = emu::bind_basic_launch(&k<12>), b13 = emu::bind_basic_launch(&k<13>);
  const auto b14 = emu::bind_basic_launch(&k<14>), b15 = emu::bind_basic_launch(&k<15>), b16 = emu::bind_basic_launch(&k<16>);
  const auto b17 = emu::bind_basic_launch(&k<17>);
  char line[160];
  for (int c : {0, 1, 2, 3, 4, -1}) {
    snprintf(line, sizeof line, "cache %d", c); LAST(line, cudaFuncSetCacheConfig(k<1>, cudaFuncCache(c + wrong)));
  }
  attrs("after cache", (const void*)k<1>);
  LAST("cache null", cudaFuncSetCacheConfig((const void*)nullptr, cudaFuncCachePreferShared));
  LAST("cache not a kernel", cudaFuncSetCacheConfig((const void*)&attrs, cudaFuncCachePreferShared));
  for (int c : {0, 1, 2, 3, -1}) {
    snprintf(line, sizeof line, "sharedcfg %d", c); LAST(line, cudaFuncSetSharedMemConfig(k<2>, cudaSharedMemConfig(c + wrong)));
  }
  attrs("after sharedcfg", (const void*)k<2>);
  LAST("sharedcfg null", cudaFuncSetSharedMemConfig((const void*)nullptr, cudaSharedMemBankSizeFourByte));
  LAST("sharedcfg not a kernel", cudaFuncSetSharedMemConfig((const void*)&attrs, cudaSharedMemBankSizeFourByte));
  const int values[] = {-2, -1, 0, 1, 2, 3, 8, 50, 100, 101, 1024, 49152, 101376, 101377};
  const void* fs[] = {(const void*)k<8>, (const void*)k<9>, (const void*)k<10>, (const void*)k<11>, (const void*)k<12>,
                      (const void*)k<13>, (const void*)k<14>, (const void*)k<15>, (const void*)k<16>, (const void*)k<17>};
  for (int id = 8; id <= 17; ++id) {
    snprintf(line, sizeof line, "attribute %d initial", id); attrs(line, fs[id - 8]);
    for (int v : values) {
      snprintf(line, sizeof line, "set %d %d", id, v); LAST(line, cudaFuncSetAttribute(fs[id - 8], cudaFuncAttribute(id >= 16 ? id - wrong : id), v + wrong));
      snprintf(line, sizeof line, "set %d %d", id, v); attrs(line, fs[id - 8]);
    }
  }
  LAST("set null", cudaFuncSetAttribute((const void*)nullptr, cudaFuncAttributePreferredSharedMemoryCarveout, 50));
  LAST("set not a kernel", cudaFuncSetAttribute((const void*)&attrs, cudaFuncAttributePreferredSharedMemoryCarveout, 50));
  // A failed call, then each setter: does a success clear the last error? (The capture fails with an occupancy query; any refused call does.)
  const auto fail = [&] { cudaFuncSetCacheConfig(k<3>, cudaFuncCache(4 - wrong)); };
  fail(); LAST("then cache", cudaFuncSetCacheConfig(k<3>, cudaFuncCachePreferL1));
  fail(); LAST("then sharedcfg", cudaFuncSetSharedMemConfig(k<3>, cudaSharedMemBankSizeDefault));
  fail(); LAST("then carveout", cudaFuncSetAttribute(k<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 25));
  int* d = nullptr; cudaMalloc(&d, 4096);
  void* args[] = {&d};
  LAST("launch after attributes", cudaLaunchKernel((const void*)k<16>, dim3(1), dim3(32), args, 0, nullptr));
  LAST("launch after cache", cudaLaunchKernel((const void*)k<1>, dim3(1), dim3(32), args, 0, nullptr));
  int h[32]; cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost); printf("launch values %d %d\n", h[0], h[31]);
  cudaFree(d);
  (void)b1; (void)b2; (void)b3; (void)b8; (void)b9; (void)b10; (void)b11; (void)b12; (void)b13; (void)b14; (void)b15; (void)b16; (void)b17;
}
