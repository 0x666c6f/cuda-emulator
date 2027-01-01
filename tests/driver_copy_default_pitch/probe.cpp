// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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

// one side: type, offset in the buffer or -1 for null, x, y, z, pitch, height
struct Side { int type; long at; size_t x, y, z, pitch, height; };

static CUDA_MEMCPY3D copy(const Side& from, const Side& to, size_t w, size_t h, size_t d) {
  CUDA_MEMCPY3D c{};
  c.srcMemoryType = static_cast<CUmemorytype>(from.type);
  const CUdeviceptr a = from.at < 0 ? 0 : src + static_cast<CUdeviceptr>(from.at), b = to.at < 0 ? 0 : dst + static_cast<CUdeviceptr>(to.at);
  if (from.type == CU_MEMORYTYPE_HOST) c.srcHost = reinterpret_cast<void*>(a); else c.srcDevice = a;
  c.srcXInBytes = from.x; c.srcY = from.y; c.srcZ = from.z; c.srcPitch = from.pitch; c.srcHeight = from.height;
  c.dstMemoryType = static_cast<CUmemorytype>(to.type);
  if (to.type == CU_MEMORYTYPE_HOST) c.dstHost = reinterpret_cast<void*>(b); else c.dstDevice = b;
  c.dstXInBytes = to.x; c.dstY = to.y; c.dstZ = to.z; c.dstPitch = to.pitch; c.dstHeight = to.height;
  c.WidthInBytes = w; c.Height = h; c.Depth = d;
  return c;
}

static CUDA_MEMCPY2D flat(const CUDA_MEMCPY3D& c) {
  CUDA_MEMCPY2D p{};
  p.srcMemoryType = c.srcMemoryType; p.srcDevice = c.srcDevice; p.srcXInBytes = c.srcXInBytes; p.srcY = c.srcY; p.srcPitch = c.srcPitch;
  p.dstMemoryType = c.dstMemoryType; p.dstDevice = c.dstDevice; p.dstXInBytes = c.dstXInBytes; p.dstY = c.dstY; p.dstPitch = c.dstPitch;
  p.WidthInBytes = c.WidthInBytes; p.Height = c.Height;
  return p;
}

// Prints the result of a call and the memory after it
template <class Call>
static void now(const char* how, Call call) {
  fill();
  const int r = static_cast<int>(call());
  NEED(cuStreamSynchronize(stream));
  std::printf(" %s %d %08x", how, r, digest());
}

// The same for a call on a stream that records a graph, which then runs
template <class Call>
static void recorded(const char* how, Call call) {
  CUgraph graph;
  CUgraphExec exec;
  size_t nodes = 0;
  fill();
  NEED(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
  const int r = static_cast<int>(call());
  NEED(cuStreamEndCapture(stream, &graph));
  NEED(cuGraphGetNodes(graph, nullptr, &nodes));
  NEED(cuGraphInstantiate(&exec, graph, 0));
  const int launch = static_cast<int>(cuGraphLaunch(exec, stream));
  NEED(cuStreamSynchronize(stream));
  std::printf(" %s %d nodes %zu launch %d %08x", how, r, nodes, launch, digest());
  NEED(cuGraphExecDestroy(exec));
  NEED(cuGraphDestroy(graph));
}

static void box(const char* name, const Side& from, const Side& to, size_t w, size_t h, size_t d) {
  const CUDA_MEMCPY3D c = copy(from, to, w, h, d);
  std::printf("%s", name);
  now("3d", [&] { return cuMemcpy3D(&c); });
  now("async", [&] { return cuMemcpy3DAsync(&c, stream); });
  recorded("recorded", [&] { return cuMemcpy3DAsync(&c, stream); });
  const CUDA_MEMCPY2D p = flat(c);
  std::printf("\n%s", name);
  now("2d", [&] { return cuMemcpy2D(&p); });
  now("unaligned", [&] { return cuMemcpy2DUnaligned(&p); });
  now("async", [&] { return cuMemcpy2DAsync(&p, stream); });
  recorded("recorded", [&] { return cuMemcpy2DAsync(&p, stream); });
  std::printf("\n");
}

int main() {
  CUdevice device;
  NEED(cuInit(0));
  NEED(cuDeviceGet(&device, 0));
  NEED(cuDevicePrimaryCtxRetain(&ctx, device));
  NEED(cuCtxSetCurrent(ctx));
  NEED(cuStreamCreate(&stream, 0));
  NEED(cuMemAlloc(&dst, kBytes));
  NEED(cuMemAlloc(&src, kBytes));
#define BOX(name, ...) box(#name, __VA_ARGS__);
#include "cases.inc"
  std::fflush(stdout);
  std::_Exit(0);
}
