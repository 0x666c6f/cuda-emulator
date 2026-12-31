// SPDX-License-Identifier: Apache-2.0
// Limits, flags and the cache setting of contexts. Nothing is launched, and no
// memory is allocated by the program. Sizes stay below 8 MB.
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#define OK(x) do { if (const int bad = static_cast<int>(x)) { printf("line %d: %d\n", __LINE__, bad); exit(2); } } while (0)
static CUcontext primary, own;

static void limits() {
  for (int l = 0; l < 11; ++l) {
    size_t v = 7;
    const int r = cuCtxGetLimit(&v, static_cast<CUlimit>(l));
    printf(" %d:%zu", r, v);
  }
  printf("\n");
}
static void flags() {
  unsigned state = 99, driver = 99, runtime = 99;
  int active = 9;
  OK(cuDevicePrimaryCtxGetState(0, &state, &active));
  const int r = cuCtxGetFlags(&driver);
  printf(" state %u %d context %d:%u", state, active, r, driver);
  const int q = cudaGetDeviceFlags(&runtime);
  printf(" device %d:%u\n", q, runtime);
}
static int set(int limit, size_t v, bool runtime) {
  return runtime ? static_cast<int>(cudaDeviceSetLimit(static_cast<cudaLimit>(limit), v))
                 : static_cast<int>(cuCtxSetLimit(static_cast<CUlimit>(limit), v));
}
static void only(CUcontext c) {  // make it the only current context, or none
  CUcontext x;
  while (cuCtxPopCurrent(&x) == CUDA_SUCCESS) {}
  if (c) OK(cuCtxPushCurrent(c));
}

static unsigned state = 1;
static unsigned below(unsigned n) { return (state = state * 1103515245u + 12345u) / 65536 % n; }

int main() {
  size_t v = 7;
  unsigned f = 99;
  int active = 9;
  CUfunc_cache c;
  printf("before cuInit %d %d %d %d %d %d\n", cuCtxGetLimit(&v, CU_LIMIT_STACK_SIZE), cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 1024),
         cuCtxGetFlags(&f), cuCtxSetFlags(0), cuCtxGetCacheConfig(&c), cuDevicePrimaryCtxSetFlags(0, 0));
  OK(cuInit(0));
  printf("no context %d %d %d %d %d %d, bad arguments %d %d %d\n", cuCtxGetLimit(&v, CU_LIMIT_STACK_SIZE),
         cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 1024), cuCtxGetFlags(&f), cuCtxSetFlags(0), cuCtxGetCacheConfig(&c),
         cuCtxSetCacheConfig(CU_FUNC_CACHE_PREFER_L1), cuCtxGetLimit(nullptr, static_cast<CUlimit>(77)),
         cuCtxSetLimit(static_cast<CUlimit>(77), 0), cuCtxSetFlags(3));

  printf("state without an output %d %d %d\n", cuDevicePrimaryCtxGetState(0, &f, nullptr),
         cuDevicePrimaryCtxGetState(0, nullptr, &active), cuDevicePrimaryCtxGetState(0, nullptr, nullptr));

  for (unsigned how : {0u, 1u}) {
    CUcontext now = nullptr;
    const int r = cudaInitDevice(0, 4, how);
    OK(cuCtxGetCurrent(&now));
    printf("cudaInitDevice %d current %d", r, now != nullptr);
    flags();
    only(nullptr);
    OK(cuDevicePrimaryCtxReset(0));
  }

  // Flags of the primary context before it is active, while it is, and after.
  for (unsigned base : {0u, 128u, 256u}) {
    for (unsigned low = 0; low < 32; ++low) {
      printf("primary %u: %d", base + low, cuDevicePrimaryCtxSetFlags(0, base + low));
      flags();
      OK(cuDevicePrimaryCtxRetain(&primary, 0));
      only(primary);
      printf(" active");
      flags();
      only(nullptr);
      OK(cuDevicePrimaryCtxReset(0));
      OK(cuDevicePrimaryCtxGetState(0, &f, &active));
      printf(" reset %u\n", f);
    }
  }
  OK(cuDevicePrimaryCtxRetain(&primary, 0));
  only(primary);
  for (unsigned base : {0u, 128u, 256u}) {
    for (unsigned low = 0; low < 32; ++low) {
      CUcontext made = nullptr;
      const int r = cuCtxCreate(&made, nullptr, base + low, 0);
      printf("create %u: %d", base + low, r);
      flags();
      if (!r) OK(cuCtxDestroy(made));
    }
  }
  OK(cuCtxCreate(&own, nullptr, CU_CTX_SCHED_SPIN | CU_CTX_MAP_HOST, 0));
  only(primary);
  printf("fresh primary");
  limits();
  only(own);
  printf("fresh own");
  limits();

  // Each limit and size, through the driver and the runtime.
  for (int limit = -1; limit < 12; ++limit) {
    for (size_t size : {0, 1, 15, 16, 17, 31, 32, 33, 128, 129, 1000, 1008, 1020, 1024, 65536, 393215, 393217, 1572864, 1572865,
                        4194304, 4194305, 8000000}) {
      if (limit == 0 && size > 65536) continue;
      printf("limit %d %zu:", limit, size);
      for (bool runtime : {false, true}) {
        v = 7;
        const int r = set(limit, size, runtime);
        const int g = cuCtxGetLimit(&v, static_cast<CUlimit>(limit));
        printf(" %d %d:%zu", r, g, v);
        v = 7;
        const int q = cudaDeviceGetLimit(&v, static_cast<cudaLimit>(limit));
        printf("=%d:%zu", q, v);
      }
      printf(" null %d %d\n", cuCtxGetLimit(nullptr, static_cast<CUlimit>(limit)),
             cudaDeviceGetLimit(nullptr, static_cast<cudaLimit>(limit)));
    }
  }

  // Pseudo-random limits of the two contexts.
  for (int step = 0; step < 300; ++step) {
    const bool mine = below(2) != 0, runtime = below(2) != 0;
    const int limit = static_cast<int>(below(3) ? 0 : below(7));
    const size_t size = limit == 0 ? below(100) : limit == 5 ? below(140) : below(8) * 1000000 + below(30000);
    only(mine ? own : primary);
    printf("step %d: %d %d %d %zu %d", step, mine, runtime, limit, size, set(limit, size, runtime));
    limits();
  }

  // Pseudo-random flags, with the primary context, the other or none current.
  for (int step = 0; step < 400; ++step) {
    const unsigned current = below(3), call = below(4), high = below(9);
    const unsigned value = below(32) + (high == 0 ? 256 : high < 3 ? 128 : 0), how = below(5);
    only(current == 0 ? primary : current == 1 ? own : nullptr);
    const int r = call == 0   ? static_cast<int>(cuCtxSetFlags(value))
                  : call == 1 ? static_cast<int>(cuDevicePrimaryCtxSetFlags(0, value))
                  : call == 2 ? static_cast<int>(cudaSetDeviceFlags(value))
                              : static_cast<int>(cudaInitDevice(0, value, how));
    only(current == 0 ? primary : current == 1 ? own : nullptr);
    printf("flags %d: %u %u %u %u %d", step, current, call, value, how, r);
    flags();
  }
  printf("bad device %d %d %d null %d", cudaInitDevice(1, 0, 0), cudaInitDevice(1, 3, 1), cudaInitDevice(-1, 256, 1),
         cudaGetDeviceFlags(nullptr));
  only(primary);
  printf(" %d\n", cuCtxGetFlags(nullptr));

  // The cache setting belongs to a context as well.
  for (int config : {-1, 0, 1, 2, 3, 4}) {
    printf("cache %d:", config);
    for (bool mine : {false, true}) {
      only(mine ? own : primary);
      const int r = mine ? static_cast<int>(cudaDeviceSetCacheConfig(static_cast<cudaFuncCache>(config)))
                         : static_cast<int>(cuCtxSetCacheConfig(static_cast<CUfunc_cache>(config)));
      OK(cuCtxGetCacheConfig(&c));
      printf(" %d %d", r, static_cast<int>(c));
    }
    printf("\n");
  }
  OK(cuCtxSetCacheConfig(CU_FUNC_CACHE_PREFER_NONE));
  only(primary);
  OK(cuCtxGetCacheConfig(&c));
  printf("cache of the primary context %d null %d\n", static_cast<int>(c), cuCtxGetCacheConfig(nullptr));

  only(nullptr);
  OK(cuDevicePrimaryCtxReset(0));
  OK(cuDevicePrimaryCtxRetain(&primary, 0));
  only(primary);
  OK(cuCtxGetCacheConfig(&c));
  printf("after a reset, cache %d,", static_cast<int>(c));
  flags();
  limits();
  only(own);
  printf("own context, still");
  limits();
}
