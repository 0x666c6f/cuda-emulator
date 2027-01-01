// SPDX-License-Identifier: Apache-2.0
// Advice and prefetches for managed memory, and what the queries of a range
// give back. Allocations are small, and no memory is read or written by a
// copy or a kernel.
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <sys/mman.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

#define OK(x) do { if (const int bad = static_cast<int>(x)) { printf("line %d: %d\n", __LINE__, bad); exit(2); } } while (0)
static constexpr size_t K = 1024, SIZE = 64 * K;
static CUstream stream;

static CUdeviceptr managed(size_t size = SIZE) {
  CUdeviceptr p;
  OK(cuMemAllocManaged(&p, size, CU_MEM_ATTACH_GLOBAL));
  return p;
}
static int advise(CUdeviceptr p, size_t n, int advice, int type, int id, bool runtime = false) {
  if (runtime) {
    return cudaMemAdvise(reinterpret_cast<void*>(p), n, static_cast<cudaMemoryAdvise>(advice), {static_cast<cudaMemLocationType>(type), {id}});
  }
  return cuMemAdvise(p, n, static_cast<CUmem_advise>(advice), {static_cast<CUmemLocationType>(type), {id}});
}
static int prefetch(CUdeviceptr p, size_t n, int type, int id, int how = 0) {
  CUmemLocation l = {static_cast<CUmemLocationType>(type), {id}};
  cudaMemLocation c = {static_cast<cudaMemLocationType>(type), {id}};
  void* v = reinterpret_cast<void*>(p);
  size_t first = 0;
  const int r = how == 0   ? static_cast<int>(cuMemPrefetchAsync(p, n, l, 0, stream))
                : how == 1 ? static_cast<int>(cudaMemPrefetchAsync(v, n, c, 0, stream))
                : how == 2 ? static_cast<int>(cuMemPrefetchBatchAsync(&p, &n, 1, &l, &first, 1, 0, stream))
                           : static_cast<int>(cudaMemPrefetchBatchAsync(&v, &n, 1, &c, &first, 1, 0, stream));
  OK(cuStreamSynchronize(stream));
  return r;
}
// The eight attributes, with room for three processors that access the range.
static void show(CUdeviceptr p, size_t n, bool runtime = false) {
  int v[10];
  for (int& x : v) x = 77;
  void* data[8];
  size_t sizes[8];
  CUmem_range_attribute attrs[8];
  cudaMemRangeAttribute rt[8];
  for (int i = 0, at = 0; i < 8; ++i) {
    attrs[i] = static_cast<CUmem_range_attribute>(i + 1);
    rt[i] = static_cast<cudaMemRangeAttribute>(i + 1);
    sizes[i] = i == 2 ? 12 : 4;
    data[i] = &v[at];
    at += i == 2 ? 3 : 1;
  }
  const int r = runtime ? static_cast<int>(cudaMemRangeGetAttributes(data, sizes, rt, 8, reinterpret_cast<void*>(p), n))
                        : static_cast<int>(cuMemRangeGetAttributes(data, sizes, attrs, 8, p, n));
  printf(" (%d", r);
  for (int x : v) printf(" %d", x);
  printf(")");
}

static void locations() {
  for (int advice = 0; advice < 8; ++advice) {
    for (int type = 0; type < 8; ++type) {
      for (int id : {-1, 0, 1}) {
        printf("advise %d %d %d", advice, type, id);
        for (bool runtime : {false, true}) {
          const CUdeviceptr p = managed();
          if (advice == 2 || advice == 4) OK(advise(p, SIZE, advice - 1, 1, 0));
          if (advice == 6) { OK(advise(p, SIZE, 5, 1, 0)); OK(advise(p, SIZE, 5, 2, 0)); }
          printf(" %d", advise(p, SIZE, advice, type, id, runtime));
          show(p, SIZE, runtime);
          OK(cuMemFree(p));
        }
        printf("\n");
      }
    }
  }
  for (int type = 0; type < 8; ++type) {
    for (int id : {-1, 0, 1}) {
      printf("prefetch %d %d", type, id);
      for (int how = 0; how < 4; ++how) {
        const CUdeviceptr p = managed();
        printf(" %d", prefetch(p, SIZE, type, id, how));
        show(p, SIZE);
        OK(cuMemFree(p));
      }
      printf("\n");
    }
  }
}

// Advice and prefetches for parts of 128 KB, each followed by a query of another part.
static unsigned state = 1;
static unsigned below(unsigned n) { return (state = state * 1103515245u + 12345u) / 65536 % n; }
static void parts() {
  const size_t size = 128 * K;
  const CUdeviceptr p = managed(size);
  for (int step = 0; step < 400; ++step) {
    size_t at[2], n[2];
    for (int i : {0, 1}) {
      at[i] = below(32) * 4096 + (below(2) ? below(4096) : 0);
      n[i] = 1 + (below(3) * 4096 + below(4096)) * (below(4) ? 1 : 8);  // some go past the end
    }
    const int what = 1 + static_cast<int>(below(8)), type = 1 + static_cast<int>(below(what > 6 ? 4 : 2));
    const int r = what > 6 ? prefetch(p + at[0], n[0], type, 0) : advise(p + at[0], n[0], what, type, 0);
    printf("part %d: %d %d %zu %zu %d, %zu %zu", step, what, type, at[0], n[0], r, at[1], n[1]);
    show(p + at[1], n[1]);
    printf("\n");
  }
  OK(cuMemFree(p));
}

static void queries() {
  const CUdeviceptr p = managed();
  OK(advise(p, SIZE, 1, 1, 0));
  OK(advise(p, SIZE, 5, 1, 0));
  OK(advise(p, SIZE, 5, 2, 0));
  for (int attr = 0; attr < 10; ++attr) {
    printf("query %d", attr);
    for (size_t size : {0, 1, 3, 4, 5, 6, 8, 12, 16}) {
      int v[4] = {77, 77, 77, 77};
      const int r = cuMemRangeGetAttribute(v, size, static_cast<CUmem_range_attribute>(attr), p, SIZE);
      printf(" %d:%d,%d,%d,%d", r, v[0], v[1], v[2], v[3]);
    }
    int v = 77;
    printf(" null %d range %d %d", cuMemRangeGetAttribute(nullptr, 4, static_cast<CUmem_range_attribute>(attr), p, SIZE),
           cuMemRangeGetAttribute(&v, 4, static_cast<CUmem_range_attribute>(attr), p, 0),
           cuMemRangeGetAttribute(&v, 4, static_cast<CUmem_range_attribute>(attr), 0, SIZE));
    printf(" %d %d\n", cuMemRangeGetAttribute(&v, 4, static_cast<CUmem_range_attribute>(attr), p, SIZE + 1), v);
  }
  // One bad entry of three: nothing is written.
  for (int bad = 0; bad < 4; ++bad) {
    int v[3] = {77, 77, 77};
    void* data[3] = {&v[0], &v[1], bad == 1 ? nullptr : &v[2]};
    size_t sizes[3] = {4, 4, bad == 2 ? 8u : 4u};
    CUmem_range_attribute attrs[3] = {CU_MEM_RANGE_ATTRIBUTE_READ_MOSTLY, CU_MEM_RANGE_ATTRIBUTE_ACCESSED_BY,
                                      static_cast<CUmem_range_attribute>(bad == 3 ? 9 : 2)};
    const int r = cuMemRangeGetAttributes(data, sizes, attrs, 3, p, SIZE);
    printf("three %d %d:%d,%d,%d none %d\n", bad, r, v[0], v[1], v[2], cuMemRangeGetAttributes(data, sizes, attrs, 0, p, SIZE));
  }
  OK(cuMemFree(p));
}

static void kinds() {
  const auto pages = [] {
    void* p = mmap(nullptr, SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) exit(3);
    memset(p, 1, SIZE);
    return p;
  };
  CUdeviceptr device;
  void* host;
  void* const registered = pages();
  OK(cuMemAlloc(&device, SIZE));
  OK(cuMemHostAlloc(&host, SIZE, 0));
  OK(cuMemHostRegister(registered, SIZE, 0));
  const struct { const char* name; CUdeviceptr p; } all[] = {{"managed", managed()}, {"device", device},
      {"host", reinterpret_cast<CUdeviceptr>(host)}, {"registered", reinterpret_cast<CUdeviceptr>(registered)},
      {"pageable", reinterpret_cast<CUdeviceptr>(pages())}, {"null", 0}};
  for (const auto& k : all) {
    const bool bounded = strcmp(k.name, "pageable") != 0;
    for (int advice = 1; advice < 7; ++advice) {
      printf("%s %d", k.name, advice);
      for (int type = 0; type < 6; ++type) {
        for (int id : {-1, 0, 1}) printf(" %d", advise(k.p, 4096, advice, type, id));
        printf(" %d", advise(k.p, 0, advice, type, 0));
        if (bounded) printf(" %d", advise(k.p, SIZE + 1, advice, type, 0));
      }
      printf("\n");
    }
    printf("%s prefetch", k.name);
    for (int type = 0; type < 6; ++type) {
      for (int id : {-1, 0, 1}) printf(" %d", prefetch(k.p, 4096, type, id));
      printf(" %d", prefetch(k.p, 0, type, 0));
      if (bounded) printf(" %d", prefetch(k.p, SIZE + 1, type, 0));
    }
    show(k.p, 4096);
    printf("\n");
  }
}

int main() {
  CUcontext ctx;
  OK(cuInit(0));
  OK(cuDevicePrimaryCtxRetain(&ctx, 0));
  OK(cuCtxSetCurrent(ctx));
  OK(cuStreamCreate(&stream, 0));
  locations();
  parts();
  queries();
  kinds();
}
