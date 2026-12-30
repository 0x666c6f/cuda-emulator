// SPDX-License-Identifier: Apache-2.0
// cuMemGetAccess for memory that is not from the virtual memory calls. Only
// addresses are asked for. No memory is read or written.
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#define OK(x) do { if (const int e = static_cast<int>(x)) { printf("line %d: %d\n", __LINE__, e); exit(2); } } while (0)

static void ask(const char* name, CUdeviceptr p, bool flag = true) {
  printf("%s", name);
  for (int type : {0, 1, 2, 3, 4, 99}) {
    for (int id : {0, -1, 7}) {
      CUmemLocation l{};
      l.type = static_cast<CUmemLocationType>(type);
      l.id = id;
      unsigned long long f = 9;
      const int r = cuMemGetAccess(flag ? &f : nullptr, &l, p);
      printf(" %d/%llu", r, f);
    }
  }
  unsigned long long f = 9;
  const int r = cuMemGetAccess(&f, nullptr, p);
  printf(" %d/%llu\n", r, f);
}
template <class T> static void ask(const char* name, T* p) { ask(name, static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p))); }
static void ask_all(const char* name, CUdeviceptr p, size_t size) {
  for (size_t at : {size_t{0}, size_t{1}, size - 1}) {
    printf("%zx ", at);
    ask(name, p + at);
  }
}

int main() {
  constexpr size_t N = 65536, big = size_t{6} << 20;
  CUcontext ctx;
  CUdeviceptr d, own = 0;
  void* h;
  size_t pitch;
  OK(cuInit(0));
  OK(cuDevicePrimaryCtxRetain(&ctx, 0));
  OK(cuCtxSetCurrent(ctx));
  OK(cuMemAlloc(&d, 4096)); ask_all("cuMemAlloc", d, 4096); own = d;
  OK(cuMemAlloc(&d, big)); ask_all("cuMemAlloc_big", d, big);
  OK(cuMemAllocPitch(&d, &pitch, 100, 4, 4)); ask("cuMemAllocPitch", d);
  OK(cuMemAllocManaged(&d, 4096, CU_MEM_ATTACH_GLOBAL)); ask_all("cuMemAllocManaged", d, 4096);
  OK(cuMemAllocManaged(&d, 4096, CU_MEM_ATTACH_HOST)); ask("cuMemAllocManaged_host", d);
  OK(cuMemAllocHost(&h, 4096)); ask("cuMemAllocHost", h);
  for (unsigned int flags : {0u, 1u, 2u, 4u}) {
    OK(cuMemHostAlloc(&h, 4096, flags));
    printf("%u ", flags);
    ask("cuMemHostAlloc", h);
  }
  CUstream stream;
  CUmemoryPool pool;
  CUmemPoolProps props{};
  props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
  props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  OK(cuStreamCreate(&stream, 0));
  OK(cuMemAllocAsync(&d, 4096, stream));
  OK(cuStreamSynchronize(stream));
  ask("cuMemAllocAsync", d);
  OK(cuMemPoolCreate(&pool, &props));
  OK(cuMemAllocFromPoolAsync(&d, 4096, pool, stream));
  OK(cuStreamSynchronize(stream));
  ask("cuMemAllocFromPoolAsync", d);
  OK(cudaMalloc(&h, 64)); ask("cudaMalloc", h);
  OK(cudaMallocHost(&h, 64)); ask("cudaMallocHost", h);
  OK(cudaMallocManaged(&h, 64)); ask("cudaMallocManaged", h);

  int local = 0;
  void* plain = aligned_alloc(N, N);
  ask("malloc", plain);
  OK(cuMemHostRegister(plain, N, 0));
  ask_all("registered", static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(plain)), N);
  OK(cuMemHostUnregister(plain));
  ask("unregistered", plain);
  free(plain);
  ask("stack", &local);
  ask("one", CUdeviceptr{1});
  ask("null", CUdeviceptr{0});
  ask("no_flags", own, false);
  return 0;
}
