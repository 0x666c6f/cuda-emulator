// SPDX-License-Identifier: Apache-2.0
// The functions of the runtime that a kernel can call, but for launches: what they give, the last error behind each, and what copies, sets, streams and events do.
// program.cu and module.cu have these kernels
#pragma once
#include <cuda_runtime.h>

#include <cstring>

#include "record.h"

__global__ void plain(int* p) { *p = 5; }
__global__ void shared(int* p) {
  __shared__ int room[1000];
  room[*p] = 3;
  __syncthreads();
  *p = room[*p + threadIdx.x];
}
__global__ void add(char* p, int n, int by) {
  for (int i = 0; i < n; i++) p[i] = char(p[i] + by);
}

__device__ unsigned hash(const char* text) {
  unsigned h = 2166136261u;
  if (!text) return 0;
  for (; *text; text++) h = (h ^ (unsigned char)*text) * 16777619u;
  return h;
}

struct Say {  // it asks for the last error behind the call, and so takes it. A value comes behind that: say(call)(value)
  Record* r;
  struct Value {
    Line* at;
    __device__ void operator()(long long value) const { at->value = value; }
  };
  __device__ Value operator()(int error) const {
    Line* const at = &r->line[r->lines++];
    at->error = error, at->last = cudaGetLastError(), at->value = 0;
    return {at};
  }
};

/* What the host knows too */
extern "C" __global__ void device(Record* r, int part) {
  const Say say{r};
  int n = -7;
  size_t s = 99;
  switch (part) {
    case 0:
      say(cudaGetDevice(&n))(n);
      n = -7, say(cudaGetDeviceCount(&n))(n);
      n = -7, say(cudaRuntimeGetVersion(&n))(n);
      break;
    case 1:
      // One attribute is younger than the driver of the GB10
      for (int a = 1; a < cudaDevAttrMax; a++)
        if (a != cudaDevAttrAtomicReductionSupported) n = -7, say(cudaDeviceGetAttribute(&n, cudaDeviceAttr(a), 0))(n);
      break;
    case 2:
      for (int d : {-1, 0, 1, 7}) n = -7, say(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d))(n);
      break;
    case 3:
      for (int l = 0; l < 12; l++) s = 99, say(cudaDeviceGetLimit(&s, cudaLimit(l)))((long long)s);
      break;
    case 4: {
      cudaFuncCache c = cudaFuncCache(9);
      say(cudaDeviceGetCacheConfig(&c))(c);
    } break;
    case 5:
      for (int e = 0; e < 1024; e++) {
        Line& at = r->line[r->lines++];
        at.error = int(hash(cudaGetErrorName(cudaError_t(e)))), at.value = hash(cudaGetErrorString(cudaError_t(e)));
      }
      break;
    case 7: {  // no place for the answer
      say(cudaGetDevice(nullptr)), say(cudaGetDeviceCount(nullptr)), say(cudaRuntimeGetVersion(nullptr)), say(cudaDeviceGetAttribute(nullptr, cudaDevAttrMultiProcessorCount, 0));
      say(cudaDeviceGetLimit(nullptr, cudaLimitStackSize)), say(cudaDeviceGetCacheConfig(nullptr));
    } break;
    case 8:  // an error that no one asks for, and the next launch
      say(cudaPeekAtLastError());
      cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 7);
      break;
    case 9: say(cudaPeekAtLastError()); break;
    case 10: {
      cudaSharedMemConfig c = cudaSharedMemConfig(9);
      say(cudaDeviceGetSharedMemConfig(&c))(c);
    } break;
    case 11:
      say(cudaGraphKernelNodeSetGridDim(nullptr, dim3(1, 1, 1)));
      say(cudaGraphKernelNodeUpdatesApply(nullptr, 1));
      say(cudaGraphKernelNodeUpdatesApply(nullptr, 0));
      break;
    case 6: {  // the last of several errors, and what is no error of the thread
      say(cudaPeekAtLastError());
      cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 7);
      say(cudaPeekAtLastError());
      cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 7);
      cudaDeviceGetLimit(&s, cudaLimitDevRuntimeSyncDepth);
      say(cudaPeekAtLastError());
      cudaDeviceGetLimit(&s, cudaLimitDevRuntimeSyncDepth);
      cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 7);
      say(cudaPeekAtLastError());
      cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 0);
      cudaMemcpyAsync(r, r, 4, cudaMemcpyHostToDevice, nullptr);
      say(cudaPeekAtLastError());
      cudaMemcpyAsync(r, r, 4, cudaMemcpyHostToDevice, nullptr);
      cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, 7);
      say(cudaPeekAtLastError());
      say(cudaGetLastError());
    } break;
  }
}

/* Each question for a kernel without shared memory of its own, and then for one that has 4,000 bytes */
extern "C" __global__ void functions(Record* r, int part) {
  const Say say{r};
  int n = -7;
  const void* const k = part < 5 ? (const void*)plain : (const void*)shared;
  switch (part % 5) {
    case 0:
      for (int size : {1, 31, 32, 33, 64, 65, 256, 1000, 1024, 1025, 0, -1}) n = -7, say(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, size, 0))(n);
      break;
    case 1:
      for (size_t bytes : {size_t(1), size_t(1024), size_t(1025), size_t(8000), size_t(20000), size_t(40000), size_t(45152), size_t(49152), size_t(49153), size_t(200000)})
        n = -7, say(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, 64, bytes))(n);
      break;
    case 2:
      for (unsigned flags : {0u, 1u, 2u}) n = -7, say(cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(&n, k, 64, 4096, flags))(n);
      break;
    case 3: {
      cudaFuncAttributes a;
      memset(&a, 0x11, sizeof a);
      const int e = cudaFuncGetAttributes(&a, k);
      say(e)(a.maxThreadsPerBlock), say(e)((long long)a.sharedSizeBytes), say(e)(a.maxDynamicSharedSizeBytes), say(e)(a.preferredShmemCarveout), say(e)(a.cacheModeCA), say(e)(a.ptxVersion);
      say(e)(a.binaryVersion), say(e)((long long)a.constSizeBytes), say(e)((long long)a.localSizeBytes);
    } break;
    case 4: {
      cudaFuncAttributes a;
      say(cudaFuncGetAttributes(nullptr, k)), say(cudaFuncGetAttributes(&a, (const void*)nullptr));
    } break;
  }
}

extern "C" __global__ void heap(Record* r, int) {
  const Say say{r};
  void* p = nullptr;
  say(cudaMalloc(&p, 100))(p != nullptr);
  static_cast<char*>(p)[99] = 7;
  say(cudaFree(p))(0);
  say(cudaFree(nullptr))(0);
  p = r, say(cudaMalloc(&p, 0))(p == r);
  say(cudaMalloc(nullptr, 8));
}

/* Copies, sets, streams and events. `m` has ROOM bytes */
extern "C" __global__ void work(Record* r, char* m, int part) {
  const Say say{r};
  const cudaMemcpyKind on = cudaMemcpyDeviceToDevice;
  cudaStream_t t = nullptr;
  cudaEvent_t ev = nullptr;
  switch (part) {
    case 0: say(cudaMemcpyAsync(m + 128, m, 64, on, nullptr)); break;
    case 1:
      for (int kind = -1; kind < 6; kind++) say(cudaMemcpyAsync(m + 128 + 8 * (kind + 1), m, 4, cudaMemcpyKind(kind), nullptr));
      break;
    case 2:  // nothing to copy, also in a wrong direction
      for (cudaMemcpyKind kind : {on, cudaMemcpyHostToDevice, cudaMemcpyKind(9)}) {
        say(cudaMemcpyAsync(m + 128, m, 0, kind, nullptr));
        say(cudaMemcpy2DAsync(m + 128, 8, m, 8, 0, 2, kind, nullptr));
        say(cudaMemcpy2DAsync(m + 128, 8, m, 8, 4, 0, kind, nullptr));
        cudaMemcpy3DParms p;
        memset(&p, 0, sizeof p);
        p.srcPtr.ptr = m, p.dstPtr.ptr = m + 128, p.srcPtr.pitch = p.dstPtr.pitch = 8, p.srcPtr.ysize = p.dstPtr.ysize = 2, p.extent.width = 4, p.extent.height = 2, p.kind = kind;
        say(cudaMemcpy3DAsync(&p, nullptr));
      }
      break;
    case 3: say(cudaMemcpy2DAsync(m + 128, 16, m, 8, 5, 4, on, nullptr)); break;
    case 4:
      say(cudaMemcpy2DAsync(m + 128, 16, m, 8, 0, 4, on, nullptr));
      say(cudaMemcpy2DAsync(m + 128, 16, m, 8, 5, 0, on, nullptr));
      say(cudaMemcpy2DAsync(m + 128, 16, m, 8, 5, 2, cudaMemcpyHostToDevice, nullptr));
      say(cudaMemcpy2DAsync(m + 160, 16, m, 8, 5, 2, cudaMemcpyDefault, nullptr));
      break;
    case 5: say(cudaMemcpy2DAsync(m + 128, 4, m, 8, 5, 2, on, nullptr)); break;   // a pitch below the width
    case 6: say(cudaMemcpy2DAsync(m + 128, 16, m, 4, 5, 2, on, nullptr)); break;
    case 7:
    case 8:
    case 9:
    case 10: {
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      p.srcPtr.ptr = m, p.srcPtr.pitch = 8, p.srcPtr.xsize = 8, p.srcPtr.ysize = 3;
      p.dstPtr.ptr = m + 128, p.dstPtr.pitch = 16, p.dstPtr.xsize = 16, p.dstPtr.ysize = 2;
      p.extent.width = 5, p.extent.height = 2, p.extent.depth = part == 9 ? 0 : 2, p.kind = part == 10 ? cudaMemcpyDeviceToHost : on;
      if (part == 8) p.srcPos.x = 1, p.srcPos.y = 1, p.srcPos.z = 1, p.dstPos.x = 3, p.dstPos.y = 0, p.dstPos.z = 1;
      say(cudaMemcpy3DAsync(&p, nullptr));
    } break;
    case 27: {  // what is looked at first
      say(cudaMemcpy2DAsync(m + 128, 4, m, 8, 5, 0, on, nullptr));
      say(cudaMemcpy2DAsync(m + 128, 4, m, 8, 5, 2, cudaMemcpyHostToDevice, nullptr));
      say(cudaMemset2DAsync(m + 8, 4, 0, 5, 0, nullptr));
      say(cudaMemset2DAsync(m + 8, 4, 0, 0, 3, nullptr));
      cudaPitchedPtr q;
      q.ptr = m + 8, q.pitch = 4, q.xsize = 4, q.ysize = 3;
      cudaExtent x;
      x.width = 5, x.height = 2, x.depth = 2;
      say(cudaMemset3DAsync(q, 0, x, nullptr));
      x.width = 0;
      say(cudaMemset3DAsync(q, 0, x, nullptr));
      cudaMemcpy3DParms p;
      memset(&p, 0, sizeof p);
      p.srcPtr.ptr = m, p.srcPtr.pitch = 8, p.srcPtr.xsize = 8, p.srcPtr.ysize = 3;
      p.dstPtr.ptr = m + 128, p.dstPtr.pitch = 4, p.dstPtr.xsize = 4, p.dstPtr.ysize = 2;
      p.extent.width = 5, p.extent.height = p.extent.depth = 2, p.kind = on;
      say(cudaMemcpy3DAsync(&p, nullptr));
      p.dstPtr.pitch = 16, p.srcPtr.pitch = 4;
      say(cudaMemcpy3DAsync(&p, nullptr));
      p.kind = cudaMemcpyDefault, p.srcPtr.pitch = 8, p.dstPtr.pitch = 5, p.dstPtr.ysize = 1;
      say(cudaMemcpy3DAsync(&p, nullptr));
    } break;
    case 28: {  // the pitch counts from the second row on, and the rows of a slice from the second slice on
      const int sizes[][6] = {{16, 1, 16, 2, 2, 2}, {16, 2, 16, 1, 2, 2}, {16, 1, 16, 1, 2, 1}, {4, 2, 16, 2, 1, 1}, {4, 2, 16, 2, 1, 2}, {4, 2, 16, 2, 2, 1}, {16, 2, 4, 2, 1, 2}, {16, 2, 4, 2, 2, 1}, {16, 0, 16, 0, 1, 1}, {16, 0, 16, 0, 1, 2}, {0, 2, 0, 2, 1, 1}};
      for (const auto& z : sizes) {
        cudaMemcpy3DParms p;
        memset(&p, 0, sizeof p);
        p.dstPtr.ptr = m + 128, p.dstPtr.pitch = z[0], p.dstPtr.ysize = z[1], p.srcPtr.ptr = m, p.srcPtr.pitch = z[2], p.srcPtr.ysize = z[3];
        p.extent.width = 5, p.extent.height = z[4], p.extent.depth = z[5], p.kind = on;
        say(cudaMemcpy3DAsync(&p, nullptr));
        p.dstPtr.ptr = m + 64;
        say(cudaMemset3DAsync(p.dstPtr, 0, p.extent, nullptr));
        if (z[5] == 1) say(cudaMemcpy2DAsync(m + 192, z[0], m, z[2], 5, z[4], on, nullptr)), say(cudaMemset2DAsync(m + 100, z[0], 0, 5, z[4], nullptr));
      }
    } break;
    case 11: say(cudaMemsetAsync(m + 8, 0, 20, nullptr)); break;
    case 12: say(cudaMemsetAsync(m + 8, 0, 0, nullptr)); break;
    case 13: say(cudaMemset2DAsync(m + 8, 16, 0, 5, 3, nullptr)); break;
    case 14: say(cudaMemset2DAsync(m + 8, 4, 0, 5, 3, nullptr)); break;
    case 15:
    case 16: {
      cudaPitchedPtr p;
      p.ptr = m + 8, p.pitch = 16, p.xsize = 16, p.ysize = 3;
      cudaExtent x;
      x.width = 5, x.height = 2, x.depth = part == 15 ? 2 : 0;
      say(cudaMemset3DAsync(p, 0, x, nullptr));
    } break;
    case 17: {  // one stream keeps the order of all
      say(cudaStreamCreateWithFlags(&t, cudaStreamNonBlocking))(t != nullptr);
      add<<<1, 1, 0, t>>>(m, 32, 1);
      say(cudaMemcpyAsync(m + 128, m, 32, on, t));
      add<<<1, 1, 0, t>>>(m, 32, 1);
      say(cudaMemcpy2DAsync(m + 160, 8, m, 8, 8, 4, on, t));
      say(cudaMemsetAsync(m, 0, 16, t));
      add<<<1, 1, 0, t>>>(m, 32, 1);
      say(cudaStreamDestroy(t));
    } break;
    case 18:
      for (unsigned flags : {0u, 1u, 2u, 3u, 0x100u}) t = nullptr, say(cudaStreamCreateWithFlags(&t, flags))(t != nullptr);
      break;
    case 19:
      for (unsigned flags : {0u, 1u, 2u, 3u, 4u, 6u, 8u}) ev = nullptr, say(cudaEventCreateWithFlags(&ev, flags))(ev != nullptr);
      break;
    case 20: {  // an event orders two streams
      cudaStream_t u = nullptr;
      say(cudaStreamCreateWithFlags(&t, cudaStreamNonBlocking))(t != nullptr);
      say(cudaStreamCreateWithFlags(&u, cudaStreamNonBlocking))(u != nullptr && u != t);
      say(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming))(ev != nullptr);
      add<<<1, 1, 0, t>>>(m, 64, 1);
      say(cudaEventRecord(ev, t));
      say(cudaStreamWaitEvent(u, ev, 0));
      say(cudaMemcpyAsync(m + 128, m, 64, on, u));
      say(cudaEventDestroy(ev));
      say(cudaStreamDestroy(t)), say(cudaStreamDestroy(u));
    } break;
    case 21: {
      say(cudaStreamCreateWithFlags(&t, cudaStreamNonBlocking))(t != nullptr);
      say(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming))(ev != nullptr);
      say(cudaEventRecord(ev, t));
      say(cudaStreamWaitEvent(t, ev, 1));
      say(cudaStreamWaitEvent(nullptr, ev, 0));
      say(cudaEventRecord(ev, nullptr));
      say(cudaEventDestroy(ev));
    } break;
    case 22: say(cudaStreamDestroy(nullptr)); break;
    case 23: say(cudaEventDestroy(nullptr)); break;
    case 24: say(cudaEventRecord(nullptr, nullptr)); break;
    case 25: say(cudaStreamWaitEvent(nullptr, nullptr, 0)); break;
    case 26: say(cudaStreamCreateWithFlags(nullptr, cudaStreamNonBlocking)); break;
  }
}
