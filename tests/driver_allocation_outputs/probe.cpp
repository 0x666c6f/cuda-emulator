// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

#define NEED(call) do { const int r_ = static_cast<int>(call); if (r_) { std::printf("setup line %d gave %d\n", __LINE__, r_); std::fflush(stdout); std::_Exit(2); } } while (0)

static CUcontext ctx;
static CUstream stream;
static CUmemoryPool pool;


template <class P>
static const char* state(P p) { return p == (P)5 ? "kept" : p == (P)0 ? "null" : "set"; }

// The result of a call and its output, which was 5 before
template <class P, class Call, class Free>
static void one(const char* name, Call call, Free release) {
  P p = (P)5;
  const int r = static_cast<int>(call(&p));
  std::printf(" %s %d %s", name, r, state(p));
  if (p != (P)5 && p != (P)0) NEED(release(p));
}

static const auto free_device = [](CUdeviceptr p) { return cuMemFree(p); };
static const auto free_host = [](void* p) { return cuMemFreeHost(p); };
static const auto free_runtime = [](void* p) { return cudaFree(p); };

static void driver_calls(size_t n) {
  one<CUdeviceptr>("device", [&](CUdeviceptr* p) { return cuMemAlloc(p, n); }, free_device);
  one<CUdeviceptr>("managed", [&](CUdeviceptr* p) { return cuMemAllocManaged(p, n, CU_MEM_ATTACH_GLOBAL); }, free_device);
  one<void*>("host", [&](void** p) { return cuMemAllocHost(p, n); }, free_host);
  one<void*>("hostalloc", [&](void** p) { return cuMemHostAlloc(p, n, 0); }, free_host);
}

static void sizes() {
  for (size_t n : {size_t(64), size_t(0), size_t(1) << 50, SIZE_MAX}) {
    std::printf("size %zx driver", n);
    driver_calls(n);
    one<CUdeviceptr>("async", [&](CUdeviceptr* p) { return cuMemAllocAsync(p, n, stream); }, free_device);
    one<CUdeviceptr>("pool", [&](CUdeviceptr* p) { return cuMemAllocFromPoolAsync(p, n, pool, stream); }, free_device);
    std::printf(" runtime");
    one<void*>("device", [&](void** p) { return cudaMalloc(p, n); }, free_runtime);
    one<void*>("managed", [&](void** p) { return cudaMallocManaged(p, n, cudaMemAttachGlobal); }, free_runtime);
    one<void*>("host", [&](void** p) { return cudaMallocHost(p, n); }, free_host);
    one<void*>("hostalloc", [&](void** p) { return cudaHostAlloc(p, n, 0); }, free_host);
    one<void*>("async", [&](void** p) { return cudaMallocAsync(p, n, stream); }, free_runtime);
    one<void*>("pool", [&](void** p) { return cudaMallocFromPoolAsync(p, n, pool, stream); }, free_runtime);
    std::printf("\n");
  }
}

static void flags() {
  for (size_t n : {size_t(64), size_t(0)}) {
    std::printf("flags %zu", n);
    one<CUdeviceptr>("managed", [&](CUdeviceptr* p) { return cuMemAllocManaged(p, n, 9); }, free_device);
    one<void*>("hostalloc", [&](void** p) { return cuMemHostAlloc(p, n, 64); }, free_host);
    one<void*>("runtime_managed", [&](void** p) { return cudaMallocManaged(p, n, 9); }, free_runtime);
    one<void*>("runtime_hostalloc", [&](void** p) { return cudaHostAlloc(p, n, 64); }, free_host);
    std::printf("\n");
  }
}

static void no_context(const char* when) {
  std::printf("%s", when);
  driver_calls(64);
  size_t pitch = 7;
  one<CUdeviceptr>("pitch", [&](CUdeviceptr* p) { return cuMemAllocPitch(p, &pitch, 64, 2, 4); }, free_device);
  std::printf(" %zu\n", pitch);
}

static void pitched(size_t w, size_t h, size_t d, unsigned element) {
  std::printf("pitched %zx %zx %zx %u", w, h, d, element);
  size_t pitch = 7;
  one<CUdeviceptr>("driver", [&](CUdeviceptr* p) { return cuMemAllocPitch(p, &pitch, w, h, element); }, free_device);
  std::printf(" %zx", pitch);
  pitch = 7;
  one<void*>("runtime", [&](void** p) { return cudaMallocPitch(p, &pitch, w, h); }, free_runtime);
  std::printf(" %zx", pitch);
  cudaPitchedPtr q{reinterpret_cast<void*>(5), 7, 7, 7};
  const int r = static_cast<int>(cudaMalloc3D(&q, cudaExtent{w, h, d}));
  std::printf(" 3d %d %s %zx %zx %zx\n", r, state(q.ptr), q.pitch, q.xsize, q.ysize);
  if (q.ptr && r == 0) NEED(cudaFree(q.ptr));
}

int main() {
  CUdevice device;
  no_context("not_initialized");
  NEED(cuInit(0));
  NEED(cuDeviceGet(&device, 0));
  NEED(cuDevicePrimaryCtxRetain(&ctx, device));
  NEED(cuCtxSetCurrent(ctx));
  NEED(cuStreamCreate(&stream, 0));
  NEED(cuDeviceGetDefaultMemPool(&pool, device));
  sizes();
  flags();
  NEED(cuCtxSetCurrent(nullptr));
  no_context("no_context");
  NEED(cuCtxSetCurrent(ctx));
#define PITCHED(...) pitched(__VA_ARGS__);
#include "cases.inc"
  std::fflush(stdout);
  std::_Exit(0);
}
