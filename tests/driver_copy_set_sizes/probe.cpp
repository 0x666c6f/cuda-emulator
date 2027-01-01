// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

#define NEED(call) do { const int r_ = static_cast<int>(call); if (r_) { std::printf("setup line %d gave %d\n", __LINE__, r_); std::fflush(stdout); std::_Exit(2); } } while (0)

constexpr size_t kBytes = 4096;
static CUcontext ctx;
static CUstream stream;
static CUdeviceptr dst, src;

static void fill() {
  unsigned char bytes[kBytes];
  for (size_t i = 0; i < kBytes; ++i) bytes[i] = static_cast<unsigned char>(i * 7 + 1);
  NEED(cuMemcpyHtoD(src, bytes, kBytes));
  NEED(cuMemsetD8(dst, 0, kBytes));
}

static unsigned digest() {
  unsigned char bytes[kBytes];
  NEED(cuMemcpyDtoH(bytes, dst, kBytes));
  unsigned h = 2166136261u;
  for (unsigned char c : bytes) h = (h ^ c) * 16777619u;
  return h;
}


struct Side { long at; size_t x, y, z, pitch, height; };
static CUdeviceptr at(CUdeviceptr base, long offset) { return offset < 0 ? 0 : base + static_cast<CUdeviceptr>(offset); }
static void* ptr(CUdeviceptr p) { return reinterpret_cast<void*>(p); }

template <class Call>
static void now(const char* how, Call call) {
  fill();
  const int r = static_cast<int>(call());
  NEED(cuStreamSynchronize(stream));
  std::printf(" %s %d %08x", how, r, digest());
}

// The call on a stream that records, and the graph
template <class Call>
static void recorded(Call call) {
  CUgraph graph;
  CUgraphExec exec;
  size_t nodes = 0;
  fill();
  NEED(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
  const int r = static_cast<int>(call());
  NEED(cuStreamEndCapture(stream, &graph));
  NEED(cuGraphGetNodes(graph, nullptr, &nodes));
  const int made = static_cast<int>(cuGraphInstantiate(&exec, graph, 0));
  if (!made) {
    NEED(cuGraphLaunch(exec, stream));
    NEED(cuStreamSynchronize(stream));
    NEED(cuGraphExecDestroy(exec));
  }
  std::printf(" recorded %d nodes %zu made %d %08x", r, nodes, made, digest());
  NEED(cuGraphDestroy(graph));
}

static void set(const char* name, long offset, size_t pitch, size_t w, size_t h) {
  const CUdeviceptr p = at(dst, offset);
  std::printf("set %s", name);
  now("8", [&] { return cuMemsetD2D8(p, pitch, 5, w, h); });
  now("async", [&] { return cuMemsetD2D8Async(p, pitch, 5, w, h, stream); });
  recorded([&] { return cuMemsetD2D8Async(p, pitch, 5, w, h, stream); });
  now("16", [&] { return cuMemsetD2D16(p, pitch, 5, w, h); });
  now("async", [&] { return cuMemsetD2D16Async(p, pitch, 5, w, h, stream); });
  recorded([&] { return cuMemsetD2D16Async(p, pitch, 5, w, h, stream); });
  now("32", [&] { return cuMemsetD2D32(p, pitch, 5, w, h); });
  now("async", [&] { return cuMemsetD2D32Async(p, pitch, 5, w, h, stream); });
  recorded([&] { return cuMemsetD2D32Async(p, pitch, 5, w, h, stream); });
  now("runtime", [&] { return cudaMemset2D(ptr(p), pitch, 5, w, h); });
  now("async", [&] { return cudaMemset2DAsync(ptr(p), pitch, 5, w, h, stream); });
  recorded([&] { return cudaMemset2DAsync(ptr(p), pitch, 5, w, h, stream); });
  std::printf("\n");
}

static void run(const char* name, long offset, size_t n) {
  const CUdeviceptr p = at(dst, offset);
  std::printf("run %s", name);
  now("8", [&] { return cuMemsetD8(p, 5, n); });
  recorded([&] { return cuMemsetD8Async(p, 5, n, stream); });
  now("16", [&] { return cuMemsetD16(p, 5, n); });
  recorded([&] { return cuMemsetD16Async(p, 5, n, stream); });
  now("32", [&] { return cuMemsetD32(p, 5, n); });
  recorded([&] { return cuMemsetD32Async(p, 5, n, stream); });
  now("runtime", [&] { return cudaMemset(ptr(p), 5, n); });
  recorded([&] { return cudaMemsetAsync(ptr(p), 5, n, stream); });
  std::printf("\n");
}

static void solid(const char* name, long offset, size_t pitch, size_t height, size_t w, size_t h, size_t d) {
  const cudaPitchedPtr p{ptr(at(dst, offset)), pitch, pitch, height};
  const cudaExtent e{w, h, d};
  std::printf("solid %s", name);
  now("runtime", [&] { return cudaMemset3D(p, 5, e); });
  now("async", [&] { return cudaMemset3DAsync(p, 5, e, stream); });
  if (pitch < kBytes * 2) recorded([&] { return cudaMemset3DAsync(p, 5, e, stream); });
  std::printf("\n");
}

static void flat(const char* name, long from, long to, size_t spitch, size_t dpitch, size_t w, size_t h, int kind) {
  const CUdeviceptr a = at(src, from), b = at(dst, to);
  const auto k = static_cast<cudaMemcpyKind>(kind);
  std::printf("flat %s", name);
  now("runtime", [&] { return cudaMemcpy2D(ptr(b), dpitch, ptr(a), spitch, w, h, k); });
  now("async", [&] { return cudaMemcpy2DAsync(ptr(b), dpitch, ptr(a), spitch, w, h, k, stream); });
  recorded([&] { return cudaMemcpy2DAsync(ptr(b), dpitch, ptr(a), spitch, w, h, k, stream); });
  std::printf("\n");
}

static void box(const char* name, const Side& from, const Side& to, size_t w, size_t h, size_t d, int kind) {
  cudaMemcpy3DParms p{};
  p.srcPtr = cudaPitchedPtr{ptr(at(src, from.at)), from.pitch, from.pitch, from.height};
  p.srcPos = cudaPos{from.x, from.y, from.z};
  p.dstPtr = cudaPitchedPtr{ptr(at(dst, to.at)), to.pitch, to.pitch, to.height};
  p.dstPos = cudaPos{to.x, to.y, to.z};
  p.extent = cudaExtent{w, h, d};
  p.kind = static_cast<cudaMemcpyKind>(kind);
  std::printf("box %s", name);
  now("runtime", [&] { return cudaMemcpy3D(&p); });
  now("async", [&] { return cudaMemcpy3DAsync(&p, stream); });
  if (from.pitch < kBytes * 2) recorded([&] { return cudaMemcpy3DAsync(&p, stream); });
  std::printf("\n");
}

static void line(const char* name, long from, long to, size_t n, int kind) {
  void *a = ptr(at(src, from)), *b = ptr(at(dst, to));
  const auto k = static_cast<cudaMemcpyKind>(kind);
  std::printf("line %s", name);
  now("runtime", [&] { return cudaMemcpy(b, a, n, k); });
  now("async", [&] { return cudaMemcpyAsync(b, a, n, k, stream); });
  recorded([&] { return cudaMemcpyAsync(b, a, n, k, stream); });
  std::printf("\n");
}

static void type(const char* name, int from, int to, long offset, size_t x, size_t w, size_t h, size_t d) {
  CUDA_MEMCPY2D p{};
  p.srcMemoryType = static_cast<CUmemorytype>(from); p.srcDevice = at(src, offset); p.srcXInBytes = x;
  p.dstMemoryType = static_cast<CUmemorytype>(to); p.dstDevice = dst;
  p.WidthInBytes = w; p.Height = h;
  CUDA_MEMCPY3D q{};
  q.srcMemoryType = p.srcMemoryType; q.srcDevice = p.srcDevice; q.srcXInBytes = x;
  q.dstMemoryType = p.dstMemoryType; q.dstDevice = dst;
  q.WidthInBytes = w; q.Height = h; q.Depth = d;
  std::printf("type %s", name);
  now("2d", [&] { return cuMemcpy2D(&p); });
  now("async", [&] { return cuMemcpy2DAsync(&p, stream); });
  recorded([&] { return cuMemcpy2DAsync(&p, stream); });
  now("3d", [&] { return cuMemcpy3D(&q); });
  now("async", [&] { return cuMemcpy3DAsync(&q, stream); });
  recorded([&] { return cuMemcpy3DAsync(&q, stream); });
  std::printf("\n");
}

// Counts of a single row whose bytes pass 2^64. What is left of them is written.
static void wrapped_counts() {
  const size_t words = (size_t(1) << 62) + 3, halves = (size_t(1) << 63) + 3;
  std::printf("wrapped");
  now("32", [&] { return cuMemsetD32(dst, 0x01020304, words); });
  now("16", [&] { return cuMemsetD16(dst, 0x0102, halves); });
  now("row32", [&] { return cuMemsetD2D32(dst, 64, 0x01020304, words, 1); });
  now("none", [&] { return cuMemsetD32(dst, 0x01020304, words - 3); });
  std::printf("\n");
}

// Only for the CPU: a GB10 faults on these or leaves them out without an error, so they are refused here before anything moves.
static void refused() {
  const size_t top = size_t(1) << 63, part = size_t(1) << 60;
  std::printf("refused");
  now("rows8", [&] { return cuMemsetD2D8(dst, top, 5, 16, 3); });
  now("rows32", [&] { return cuMemsetD2D32(dst, 64, 5, (size_t(1) << 62) + 1, 2); });
  now("set2d", [&] { return cudaMemset2D(ptr(dst), top, 5, 16, 3); });
  now("set3d", [&] { return cudaMemset3D(cudaPitchedPtr{ptr(dst), part, part, 8}, 5, cudaExtent{16, 1, 3}); });
  now("copy2d", [&] { return cudaMemcpy2D(ptr(dst), part, ptr(src), part, 16, 17, cudaMemcpyDeviceToDevice); });
  now("many", [&] { return cudaMemcpy2D(ptr(dst), 16, ptr(src), 16, 16, part + 1, cudaMemcpyDeviceToDevice); });
  now("all8", [&] { return cuMemsetD8(dst, 5, SIZE_MAX); });
  now("all", [&] { return cudaMemset(ptr(dst), 5, SIZE_MAX - 15); });
  CUDA_MEMCPY2D p{};
  p.srcMemoryType = p.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  p.srcDevice = src; p.dstDevice = dst; p.srcPitch = p.dstPitch = top; p.WidthInBytes = 16; p.Height = 3;
  now("driver2d", [&] { return cuMemcpy2D(&p); });
  std::printf("\n");
}

int main(int argc, char**) {
  CUdevice device;
  NEED(cuInit(0));
  NEED(cuDeviceGet(&device, 0));
  NEED(cuDevicePrimaryCtxRetain(&ctx, device));
  NEED(cuCtxSetCurrent(ctx));
  NEED(cuStreamCreate(&stream, 0));
  NEED(cuMemAlloc(&dst, kBytes));
  NEED(cuMemAlloc(&src, kBytes));
  if (argc > 1) {
    refused();
    std::fflush(stdout);
    std::_Exit(0);
  }
#define SET(name, ...) set(#name, __VA_ARGS__);
#define RUN(name, ...) run(#name, __VA_ARGS__);
#define SOLID(name, ...) solid(#name, __VA_ARGS__);
#define FLAT(name, ...) flat(#name, __VA_ARGS__);
#define BOX(name, ...) box(#name, __VA_ARGS__);
#define LINE(name, ...) line(#name, __VA_ARGS__);
#define TYPE(name, ...) type(#name, __VA_ARGS__);
#include "cases.inc"
  wrapped_counts();
  std::fflush(stdout);
  std::_Exit(0);
}
