// SPDX-License-Identifier: Apache-2.0
// Allocations, frees and waits while a stream records. All arguments are valid,
// allocations are small, and no memory is read or written. For each call it
// prints the result, the state of the recording, the result of its end, and
// what an allocation gave back or whether a free took place.
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <string>
#include <thread>
#include <vector>

#define OK(x) do { if (const int bad = static_cast<int>(x)) { printf("line %d: %d\n", __LINE__, bad); exit(2); } } while (0)
static CUcontext ctx;
static CUstream idle, idle_nb;
static CUgraph graph;
static CUmemoryPool pool;
static std::string note;  // what a call did besides its result
static std::vector<std::function<void()>> later;  // frees after the recording

static void out(const void* p) { note = !p ? "null" : p == &note ? "kept" : "new"; }
static void* free_later(void* p, int r, int (*fn)(void*)) {
  if (!r && p) later.push_back([=] { OK(fn(p)); });
  return p;
}
static int free_device(void* p) { return cudaFree(p); }
static int free_host(void* p) { return cudaFreeHost(p); }
static CUdeviceptr dev(void* p) { return static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p)); }

struct Call {
  const char* name;
  std::function<void()> before;  // not while the stream records
  std::function<int()> run;
};
static void* ready;

template <class F> static Call alloc(const char* name, F f, int (*fn)(void*)) {
  return {name, [] {}, [=] {
    void* p = &note;
    const int r = f(&p);
    out(p);
    free_later(p, r, fn);
    return r;
  }};
}
// A free that was refused must work after the recording.
template <class A, class F> static Call release(const char* name, A a, F f) {
  return {name, [=] { OK(a(&ready)); }, [=] {
    const int r = f(ready);
    if (r) later.push_back([=] { note = f(ready) ? "lost" : "alive"; });
    return r;
  }};
}
static Call plain(const char* name, std::function<int()> f) { return {name, [] {}, f}; }

static std::vector<Call> calls() {
  const auto d = [](void** p) { return reinterpret_cast<CUdeviceptr*>(p); };
  return {
      alloc("cuMemAlloc", [d](void** p) -> int { return cuMemAlloc(d(p), 64); }, free_device),
      alloc("cuMemAllocPitch", [d](void** p) -> int { size_t pitch; return cuMemAllocPitch(d(p), &pitch, 16, 2, 4); }, free_device),
      alloc("cuMemAllocManaged", [d](void** p) -> int { return cuMemAllocManaged(d(p), 64, CU_MEM_ATTACH_GLOBAL); }, free_device),
      alloc("cuMemAllocHost", [](void** p) -> int { return cuMemAllocHost(p, 64); }, free_host),
      alloc("cuMemHostAlloc", [](void** p) -> int { return cuMemHostAlloc(p, 64, 0); }, free_host),
      alloc("cuMemAllocAsync", [d](void** p) -> int { return cuMemAllocAsync(d(p), 64, idle); }, free_device),
      alloc("cuMemAllocFromPoolAsync", [d](void** p) -> int { return cuMemAllocFromPoolAsync(d(p), 64, pool, idle); }, free_device),
      alloc("cudaMalloc", [](void** p) -> int { return cudaMalloc(p, 64); }, free_device),
      alloc("cudaMallocPitch", [](void** p) -> int { size_t pitch; return cudaMallocPitch(p, &pitch, 16, 2); }, free_device),
      alloc("cudaMalloc3D", [](void** p) -> int {
        cudaPitchedPtr q{*p, 0, 0, 0};
        const int r = cudaMalloc3D(&q, cudaExtent{16, 2, 2});
        *p = q.ptr;
        return r;
      }, free_device),
      alloc("cudaMalloc_nothing", [](void** p) -> int { return cudaMalloc(p, 0); }, free_device),
      alloc("cudaMallocHost_nothing", [](void** p) -> int { return cudaMallocHost(p, 0); }, free_host),
      alloc("cudaMallocManaged_nothing", [](void** p) -> int { return cudaMallocManaged(p, 0, cudaMemAttachGlobal); }, free_device),
      alloc("cudaMallocAsync_nothing", [](void** p) -> int { return cudaMallocAsync(p, 0, idle); }, free_device),
      alloc("cudaMallocManaged", [](void** p) -> int { return cudaMallocManaged(p, 64, cudaMemAttachGlobal); }, free_device),
      alloc("cudaMallocHost", [](void** p) -> int { return cudaMallocHost(p, 64); }, free_host),
      alloc("cudaHostAlloc", [](void** p) -> int { return cudaHostAlloc(p, 64, 0); }, free_host),
      alloc("cudaMallocAsync", [](void** p) -> int { return cudaMallocAsync(p, 64, idle); }, free_device),
      release("cuMemFree", [](void** p) -> int { return cudaMalloc(p, 64); }, [](void* p) -> int { return cuMemFree(dev(p)); }),
      release("cuMemFree_managed", [](void** p) -> int { return cudaMallocManaged(p, 64, cudaMemAttachGlobal); }, [](void* p) -> int { return cuMemFree(dev(p)); }),
      release("cuMemFreeHost", [](void** p) -> int { return cudaMallocHost(p, 64); }, [](void* p) -> int { return cuMemFreeHost(p); }),
      release("cuMemFreeAsync", [](void** p) -> int { return cudaMalloc(p, 64); }, [](void* p) -> int { return cuMemFreeAsync(dev(p), idle); }),
      release("cudaFree", [](void** p) -> int { return cudaMalloc(p, 64); }, [](void* p) -> int { return cudaFree(p); }),
      release("cudaFreeHost", [](void** p) -> int { return cudaMallocHost(p, 64); }, [](void* p) -> int { return cudaFreeHost(p); }),
      release("cudaFreeAsync", [](void** p) -> int { return cudaMalloc(p, 64); }, [](void* p) -> int { return cudaFreeAsync(p, idle); }),
      plain("cudaFree_null", []() -> int { return cudaFree(nullptr); }),
      plain("cuMemFree_null", []() -> int { return cuMemFree(0); }),
      plain("cuCtxSynchronize", []() -> int { return cuCtxSynchronize(); }),
      plain("cudaDeviceSynchronize", []() -> int { return cudaDeviceSynchronize(); }),
      plain("cuStreamSynchronize", []() -> int { return cuStreamSynchronize(idle); }),
      plain("cuStreamSynchronize_nb", []() -> int { return cuStreamSynchronize(idle_nb); }),
      plain("cuStreamQuery", []() -> int { return cuStreamQuery(idle); }),
      plain("cudaStreamSynchronize", []() -> int { return cudaStreamSynchronize(idle); }),
      plain("cudaStreamQuery", []() -> int { return cudaStreamQuery(idle); }),
      plain("cuStreamSynchronize_thread", []() -> int { return cuStreamSynchronize(CU_STREAM_PER_THREAD); }),
      plain("cuGraphInstantiate", []() -> int {
        CUgraphExec e;
        const int r = cuGraphInstantiate(&e, graph, 0);
        if (!r) later.push_back([=] { OK(cuGraphExecDestroy(e)); });
        return r;
      }),
      plain("cudaGraphInstantiate", []() -> int {
        cudaGraphExec_t e;
        const int r = cudaGraphInstantiate(&e, graph, 0);
        if (!r) later.push_back([=] { OK(cudaGraphExecDestroy(e)); });
        return r;
      }),
      plain("cuStreamCreate", []() -> int { CUstream s; const int r = cuStreamCreate(&s, 0); if (!r) later.push_back([=] { OK(cuStreamDestroy(s)); }); return r; }),
      plain("cuEventCreate", []() -> int { CUevent e; const int r = cuEventCreate(&e, 0); if (!r) later.push_back([=] { OK(cuEventDestroy(e)); }); return r; }),
      plain("cuMemGetInfo", []() -> int { size_t a, b; return cuMemGetInfo(&a, &b); }),
  };
}

static int status(CUstream s) {
  CUstreamCaptureStatus st;
  OK(cuStreamIsCapturing(s, &st));
  return st;
}

int main() {
  OK(cuInit(0));
  OK(cuDevicePrimaryCtxRetain(&ctx, 0));
  OK(cuCtxSetCurrent(ctx));
  OK(cuStreamCreate(&idle, 0));
  OK(cuStreamCreate(&idle_nb, CU_STREAM_NON_BLOCKING));
  OK(cuGraphCreate(&graph, 0));
  OK(cuDeviceGetDefaultMemPool(&pool, 0));
  const std::vector<Call> all = calls();
  for (const Call& c : all) {
    printf("%s", c.name);
    for (unsigned int flags : {0u, unsigned{CU_STREAM_NON_BLOCKING}}) {
      for (int mode = 0; mode < 3; ++mode) {
        for (bool elsewhere : {false, true}) {
          note.clear();
          c.before();
          CUstream s;
          CUgraph g = nullptr;
          OK(cuStreamCreate(&s, flags));
          OK(cuStreamBeginCapture(s, static_cast<CUstreamCaptureMode>(mode)));
          int r = -1;
          if (elsewhere) std::thread([&] { OK(cuCtxSetCurrent(ctx)); r = c.run(); }).join(); else r = c.run();
          printf(" %d/%d", r, status(s));
          const int e = cuStreamEndCapture(s, &g);
          if (!e) OK(cuGraphDestroy(g));
          OK(cuStreamDestroy(s));
          for (const auto& f : later) f();
          later.clear();
          printf("/%d%s%s", e, note.empty() ? "" : ":", note.c_str());
        }
      }
    }
    printf("\n");
  }
  // recordings of all modes at once, and calls after an error
  for (const char* what : {"alloc", "wait", "context"}) {
    for (bool elsewhere : {false, true}) {
      CUstream s[3];
      for (int mode = 0; mode < 3; ++mode) {
        OK(cuStreamCreate(&s[mode], 0));
        OK(cuStreamBeginCapture(s[mode], static_cast<CUstreamCaptureMode>(mode)));
      }
      printf("several %s %d", what, elsewhere);
      const auto call = [&] {
        CUdeviceptr p = 0;
        const int r = *what == 'a' ? cuMemAlloc(&p, 64) : *what == 'w' ? cuStreamQuery(idle) : cuCtxSynchronize();
        printf(" %d", r);
        if (!r && p) later.push_back([=] { OK(cuMemFree(p)); });
      };
      const auto run = [&] { if (elsewhere) std::thread([&] { OK(cuCtxSetCurrent(ctx)); call(); }).join(); else call(); };
      for (int mode = -1; mode < 3; ++mode) {
        if (mode >= 0) {
          CUgraph g = nullptr;
          const int e = cuStreamEndCapture(s[mode], &g);
          printf(" end %d", e);
          if (!e) OK(cuGraphDestroy(g));
          OK(cuStreamDestroy(s[mode]));
        }
        run();
        printf("/");
        for (int k = mode + 1; k < 3; ++k) printf("%d", status(s[k]));
      }
      printf("\n");
      for (const auto& f : later) f();
      later.clear();
    }
  }
  return 0;
}
