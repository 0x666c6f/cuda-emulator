// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

#define check(call) check_at((call), __LINE__)
static void check_at(int rc, int line) {
  if (rc != 0) {
    std::printf("setup failed at line %d: %d\n", line, rc);
    std::fflush(stdout);
    std::_Exit(2);
  }
}

static CUcontext context;

static CUdevice start() {
  check(cuInit(0));
  CUdevice dev;
  check(cuDeviceGet(&dev, 0));
  check(cuDevicePrimaryCtxRetain(&context, dev));
  check(cuCtxSetCurrent(context));
  return dev;
}

constexpr size_t N = 16;
static CUstream stream;
static CUdeviceptr a, b, source, managed;  // a and b are the targets

static char content(CUdeviceptr q) {
  unsigned char got[N];
  check(cuMemcpyDtoH(got, q, N));
  for (const unsigned char byte : got) {
    if (byte != got[0]) return '?';
  }
  return static_cast<char>('0' + got[0]);
}

// Record one call and a set of four bytes after it, then run the graph. The source has 7 while the stream records and 9 when the graph runs.
template <class Call>
static void record(const char* name, Call call) {
  check(cuMemsetD8(a, 0, 64));
  check(cuMemsetD8(b, 0, 4096));
  check(cuMemsetD8(source, 7, 64));
  check(cuStreamCreate(&stream, 0));
  check(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_RELAXED));
  const int rc = static_cast<int>(call());
  CUstreamCaptureStatus status;
  check(cuStreamGetCaptureInfo(stream, &status, nullptr, nullptr, nullptr, nullptr, nullptr));
  const int next = cuMemsetD8Async(b + 1024, 1, 4, stream);
  CUgraph graph = nullptr;
  const int end = cuStreamEndCapture(stream, &graph);
  std::printf("%s rc %d status %d next %d end %d early %c%c", name, rc, status, next, end, content(a), content(b));
  if (end == 0) {
    size_t count = 8;
    CUgraphNode nodes[8];
    check(cuGraphGetNodes(graph, nodes, &count));
    int types[16] = {};
    for (size_t i = 0; i < count; ++i) {
      CUgraphNodeType type;
      check(cuGraphNodeGetType(nodes[i], &type));
      ++types[type];
    }
    --types[CU_GRAPH_NODE_TYPE_MEMSET];  // the set after the call
    std::printf(" nodes");
    for (int type = 0; type < 16; ++type) {
      for (int i = 0; i < types[type]; ++i) std::printf(" %d", type);
    }
    check(cuMemsetD8(source, 9, 64));
    CUgraphExec run;
    check(cuGraphInstantiate(&run, graph, 0));
    const int launch = cuGraphLaunch(run, stream);
    check(cuStreamSynchronize(stream));
    std::printf(" launch %d late %c%c", launch, content(a), content(b));
    check(cuGraphExecDestroy(run));
    check(cuGraphDestroy(graph));
  }
  std::putchar('\n');
  std::fflush(stdout);
  check(cuStreamDestroy(stream));
}

static void setup() {
  check(cuMemAlloc(&a, 4096));
  check(cuMemAlloc(&b, 4096));
  check(cuMemAlloc(&source, 4096));
  check(cuMemAllocManaged(&managed, 4 << 20, CU_MEM_ATTACH_GLOBAL));
}

static void finish(CUdevice dev) {
  for (const CUdeviceptr q : {a, b, source, managed}) check(cuMemFree(q));
  check(cuDevicePrimaryCtxRelease(dev));
}

static CUDA_MEMCPY2D rows() {
  CUDA_MEMCPY2D p{};
  p.srcMemoryType = p.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  p.srcDevice = source, p.dstDevice = a;
  p.srcPitch = p.dstPitch = p.WidthInBytes = p.Height = 4;
  return p;
}

static int set3d(size_t width, size_t height, size_t depth, size_t lines) {
  cudaPitchedPtr to{};
  to.ptr = reinterpret_cast<void*>(a), to.pitch = to.xsize = 4, to.ysize = lines;
  cudaExtent extent{};
  extent.width = width, extent.height = height, extent.depth = depth;
  return cudaMemset3DAsync(to, 7, extent, stream);
}

static CUmemLocation device(int id) {
  CUmemLocation where{};
  where.type = CU_MEM_LOCATION_TYPE_DEVICE;
  where.id = id;
  return where;
}

static int prefetch_batch(CUdeviceptr q, size_t count, size_t locations, unsigned long long flags) {
  size_t size = 4 << 20, index = 0;
  CUmemLocation where = device(0);
  return cuMemPrefetchBatchAsync(&q, &size, count, &where, &index, locations, flags, stream);
}

int main() {
  const CUdevice dev = start();
  setup();
  cudaMemLocation rt_device{};
  rt_device.type = cudaMemLocationTypeDevice;
  void* rt_managed = reinterpret_cast<void*>(managed);
  void *to = reinterpret_cast<void*>(a), *from = reinterpret_cast<void*>(source);
  size_t size = 4 << 20, index = 0;
  static unsigned char host[N];
  std::memset(host, 7, N);

  record("copy2d", [&] { const auto p = rows(); return cuMemcpy2DAsync(&p, stream); });
  record("copy2d_host", [&] {
    auto p = rows();
    p.srcMemoryType = CU_MEMORYTYPE_HOST, p.srcDevice = 0, p.srcHost = host;
    return cuMemcpy2DAsync(&p, stream);
  });
  record("copy3d", [&] {
    CUDA_MEMCPY3D p{};
    p.srcMemoryType = p.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    p.srcDevice = source, p.dstDevice = a;
    p.srcPitch = p.dstPitch = p.WidthInBytes = 4;
    p.srcHeight = p.dstHeight = p.Height = p.Depth = 2;
    return cuMemcpy3DAsync(&p, stream);
  });
  record("copy", [&] { return cuMemcpyAsync(a, source, N, stream); });
  record("set2d_8", [&] { return cuMemsetD2D8Async(a, 4, 7, 4, 4, stream); });
  record("set2d_16", [&] { return cuMemsetD2D16Async(a, 4, 0x707, 2, 4, stream); });
  record("set2d_32", [&] { return cuMemsetD2D32Async(a, 4, 0x7070707, 1, 4, stream); });
  record("set2d_one_row", [&] { return cuMemsetD2D8Async(a, 0, 7, N, 1, stream); });
  record("set3d", [&] { return set3d(4, 2, 2, 2); });
  record("set3d_flat", [&] { return set3d(4, 4, 1, 4); });
  record("set3d_gap", [&] { return set3d(4, 1, 2, 3); });
  record("write32", [&] { return cuStreamWriteValue32(stream, a, 7, 0); });
  record("write64", [&] { return cuStreamWriteValue64(stream, a, 7, 0); });
  record("wait32", [&] { return cuStreamWaitValue32(stream, a, 0, CU_STREAM_WAIT_VALUE_EQ); });
  record("wait64", [&] { return cuStreamWaitValue64(stream, a, 0, CU_STREAM_WAIT_VALUE_GEQ); });
  record("write_null", [&] { return cuStreamWriteValue32(stream, 0, 7, 0); });
  record("pool", [&] {
    CUmemoryPool pool;
    CUdeviceptr q = 0;
    check(cuDeviceGetDefaultMemPool(&pool, dev));
    return cuMemAllocFromPoolAsync(&q, 64, pool, stream);
  });
  record("rt_pool", [&] {
    cudaMemPool_t pool;
    void* q = nullptr;
    check(cudaDeviceGetDefaultMemPool(&pool, 0));
    return cudaMallocFromPoolAsync(&q, 64, pool, stream);
  });

  record("peer", [&] { return cuMemcpyPeerAsync(a, context, source, context, N, stream); });
  record("peer_size0", [&] { return cuMemcpyPeerAsync(a, context, source, context, 0, stream); });
  record("peer_null", [&] { return cuMemcpyPeerAsync(0, context, source, context, N, stream); });
  record("peer_no_context", [&] { return cuMemcpyPeerAsync(a, nullptr, source, context, N, stream); });
  record("peer3d", [&] {
    CUDA_MEMCPY3D_PEER p{};
    p.srcMemoryType = p.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    p.srcDevice = source, p.dstDevice = a;
    p.srcContext = p.dstContext = context;
    p.srcPitch = p.dstPitch = p.WidthInBytes = 4;
    p.srcHeight = p.dstHeight = p.Height = p.Depth = 2;
    return cuMemcpy3DPeerAsync(&p, stream);
  });
  record("rt_peer", [&] { return cudaMemcpyPeerAsync(to, 0, from, 0, N, stream); });
  record("rt_peer3d", [&] {
    cudaMemcpy3DPeerParms p{};
    p.srcPtr.ptr = from, p.dstPtr.ptr = to;
    p.srcPtr.pitch = p.dstPtr.pitch = p.srcPtr.xsize = p.dstPtr.xsize = 4;
    p.srcPtr.ysize = p.dstPtr.ysize = 2;
    p.extent.width = 4, p.extent.height = p.extent.depth = 2;
    return cudaMemcpy3DPeerAsync(&p, stream);
  });
  record("prefetch", [&] { return cuMemPrefetchAsync_v2(managed, size, device(0), 0, stream); });
  record("prefetch_size0", [&] { return cuMemPrefetchAsync_v2(managed, 0, device(0), 0, stream); });
  record("prefetch_null", [&] { return cuMemPrefetchAsync_v2(0, size, device(0), 0, stream); });
  record("prefetch_device7", [&] { return cuMemPrefetchAsync_v2(managed, size, device(7), 0, stream); });
  record("rt_prefetch", [&] { return cudaMemPrefetchAsync(rt_managed, size, rt_device, 0, stream); });
  record("rt_prefetch_size0", [&] { return cudaMemPrefetchAsync(rt_managed, 0, rt_device, 0, stream); });
  record("prefetch_batch", [&] { return prefetch_batch(managed, 1, 1, 0); });
  record("prefetch_batch_device_memory", [&] { return prefetch_batch(a, 1, 1, 0); });
  record("prefetch_batch_empty", [&] { return prefetch_batch(managed, 0, 0, 0); });
  record("prefetch_batch_no_location", [&] { return prefetch_batch(managed, 1, 0, 0); });
  record("rt_prefetch_batch", [&] { return cudaMemPrefetchBatchAsync(&rt_managed, &size, 1, &rt_device, &index, 1, 0, stream); });
  record("discard", [&] { return cuMemDiscardBatchAsync(&managed, &size, 1, 0, stream); });
  record("discard_null", [&] { return cuMemDiscardBatchAsync(nullptr, nullptr, 1, 0, stream); });
  record("rt_discard", [&] { return cudaMemDiscardBatchAsync(&rt_managed, &size, 1, 0, stream); });
  record("discard_prefetch", [&] {
    CUmemLocation where = device(0);
    return cuMemDiscardAndPrefetchBatchAsync(&managed, &size, 1, &where, &index, 1, 0, stream);
  });
  record("rt_discard_prefetch", [&] {
    return cudaMemDiscardAndPrefetchBatchAsync(&rt_managed, &size, 1, &rt_device, &index, 1, 0, stream);
  });
  record("rt_peer_device7", [&] { return cudaMemcpyPeerAsync(to, 7, from, 0, N, stream); });

  record("copy2d_pitch", [&] { auto p = rows(); p.srcPitch = p.dstPitch = 2; return cuMemcpy2DAsync(&p, stream); });
  record("copy2d_null", [&] { auto p = rows(); p.dstDevice = 0; return cuMemcpy2DAsync(&p, stream); });
  record("set2d_width", [&] { return cuMemsetD2D8Async(a, 4, 7, 5, 4, stream); });
  record("set2d_pitch0", [&] { return cuMemsetD2D8Async(a, 0, 7, 8, 2, stream); });
  record("set2d_16_odd", [&] { return cuMemsetD2D16Async(a + 1, 4, 0x707, 2, 4, stream); });
  record("set3d_width", [&] { return set3d(5, 2, 2, 2); });
  record("write_odd", [&] { return cuStreamWriteValue32(stream, a + 2, 7, 0); });
  record("write_flag", [&] { return cuStreamWriteValue32(stream, a, 7, 9); });
  record("prefetch_flags", [&] { return cuMemPrefetchAsync_v2(managed, size, device(0), 1, stream); });
  record("rt_prefetch_flags", [&] { return cudaMemPrefetchAsync(rt_managed, size, rt_device, 1, stream); });
  record("prefetch_batch_flags", [&] { return prefetch_batch(managed, 1, 1, 1); });
  record("copy2d_width0", [&] { auto p = rows(); p.WidthInBytes = 0; return cuMemcpy2DAsync(&p, stream); });
  record("set2d_width0", [&] { return cuMemsetD2D8Async(a, 4, 7, 0, 4, stream); });
  record("set3d_width0", [&] { return set3d(0, 2, 2, 2); });
  finish(dev);
}
