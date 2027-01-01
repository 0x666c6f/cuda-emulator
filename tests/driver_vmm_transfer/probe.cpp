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

static size_t page;
static CUmemAccessDesc desc;

static CUdevice start() {
  check(cuInit(0));
  CUdevice dev;
  check(cuDeviceGet(&dev, 0));
  CUcontext ctx;
  check(cuDevicePrimaryCtxRetain(&ctx, dev));
  check(cuCtxSetCurrent(ctx));
  desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  desc.location.id = dev;
  return dev;
}

static CUmemGenericAllocationHandle create(size_t pages) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location = desc.location;
  check(cuMemGetAllocationGranularity(&page, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  CUmemGenericAllocationHandle handle;
  check(cuMemCreate(&handle, pages * page, &prop, 0));
  return handle;
}

constexpr size_t N = 16;  // each transfer has 16 bytes, those with rows have four rows of four
static unsigned char host[N], out[N];
static CUdeviceptr plain;
static CUstream stream;

static void* rt(CUdeviceptr p) { return reinterpret_cast<void*>(p); }

static int rows2d(CUdeviceptr dst, CUdeviceptr src) {
  CUDA_MEMCPY2D p{};
  p.srcMemoryType = p.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  p.srcDevice = src, p.dstDevice = dst;
  p.srcPitch = p.dstPitch = p.WidthInBytes = p.Height = 4;
  return cuMemcpy2D(&p);
}

static int rows3d(CUdeviceptr dst, CUdeviceptr src) {
  CUDA_MEMCPY3D p{};
  p.srcMemoryType = p.dstMemoryType = CU_MEMORYTYPE_DEVICE;
  p.srcDevice = src, p.dstDevice = dst;
  p.srcPitch = p.dstPitch = p.WidthInBytes = 4;
  p.srcHeight = p.dstHeight = p.Height = p.Depth = 2;
  return cuMemcpy3D(&p);
}

struct Op {
  const char* name;
  int (*run)(CUdeviceptr);
};

static const Op writes[] = {
    {"set8", [](CUdeviceptr q) { return int(cuMemsetD8(q, 0x21, N)); }},
    {"set16", [](CUdeviceptr q) { return int(cuMemsetD16(q, 0x2121, N / 2)); }},
    {"set32", [](CUdeviceptr q) { return int(cuMemsetD32(q, 0x21212121, N / 4)); }},
    {"set2d", [](CUdeviceptr q) { return int(cuMemsetD2D8(q, 4, 0x21, 4, 4)); }},
    {"set8_async", [](CUdeviceptr q) { return int(cuMemsetD8Async(q, 0x21, N, stream)); }},
    {"h2d", [](CUdeviceptr q) { return int(cuMemcpyHtoD(q, host, N)); }},
    {"h2d_async", [](CUdeviceptr q) { return int(cuMemcpyHtoDAsync(q, host, N, stream)); }},
    {"d2d_dst", [](CUdeviceptr q) { return int(cuMemcpyDtoD(q, plain, N)); }},
    {"copy2d_dst", [](CUdeviceptr q) { return rows2d(q, plain); }},
    {"copy3d_dst", [](CUdeviceptr q) { return rows3d(q, plain); }},
    {"rt_set", [](CUdeviceptr q) { return int(cudaMemset(rt(q), 0x21, N)); }},
    {"rt_set3d", [](CUdeviceptr q) {
       cudaPitchedPtr p{};
       p.ptr = rt(q), p.pitch = p.xsize = 4, p.ysize = 2;
       cudaExtent e{};
       e.width = 4, e.height = e.depth = 2;
       return int(cudaMemset3D(p, 0x21, e));
     }},
    {"rt_h2d", [](CUdeviceptr q) { return int(cudaMemcpy(rt(q), host, N, cudaMemcpyHostToDevice)); }},
};
static const Op reads[] = {
    {"d2h", [](CUdeviceptr q) { return int(cuMemcpyDtoH(out, q, N)); }},
    {"d2h_async", [](CUdeviceptr q) { return int(cuMemcpyDtoHAsync(out, q, N, stream)); }},
    {"d2d_src", [](CUdeviceptr q) { return int(cuMemcpyDtoD(plain, q, N)); }},
    {"copy2d_src", [](CUdeviceptr q) { return rows2d(plain, q); }},
    {"copy3d_src", [](CUdeviceptr q) { return rows3d(plain, q); }},
    {"rt_d2h", [](CUdeviceptr q) { return int(cudaMemcpy(out, rt(q), N, cudaMemcpyDeviceToHost)); }},
};

static const char* state(const unsigned char* bytes, size_t count, int before, int after) {
  size_t old = 0, now = 0;
  for (size_t i = 0; i < count; ++i) old += bytes[i] == before, now += bytes[i] == after;
  return old == count ? "untouched" : now == count ? "done" : "partial";
}

int main() {
  const CUdevice dev = start();
  const CUmemGenericAllocationHandle handles[2] = {create(1), create(1)};
  CUdeviceptr base;
  check(cuMemAddressReserve(&base, 3 * page, 0, 0, 0));
  check(cuMemAlloc(&plain, N));
  check(cuStreamCreate(&stream, 0));
  check(cuMemMap(base, page, 0, handles[0], 0));
  const auto grant = [&](int i, char access) {
    desc.flags = access == 'n' ? CU_MEM_ACCESS_FLAGS_PROT_NONE
                 : access == 'r' ? CU_MEM_ACCESS_FLAGS_PROT_READ : CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    check(cuMemSetAccess(base + i * page, page, &desc, 1));
  };
  for (const char a : {'n', 'r', 'w'}) {
    for (const char b : {'n', 'r', 'w', 'h'}) {
      const bool two = b != 'h';
      if (two) check(cuMemMap(base + page, page, 0, handles[1], 0));
      for (const bool cross : {false, true}) {
        const CUdeviceptr q = cross ? base + page - N / 2 : base + 64;
        const size_t here = cross && !two ? N / 2 : N;  // bytes that have memory
        const auto prepare = [&](int target, int other) {
          std::memset(host, other, N);
          std::memset(out, other, N);
          check(cuMemsetD8(plain, static_cast<unsigned char>(other), N));
          grant(0, 'w');
          if (two) grant(1, 'w');
          check(cuMemsetD8(q, static_cast<unsigned char>(target), here < N ? here : N / 2));
          if (here == N) check(cuMemsetD8(q + N / 2, static_cast<unsigned char>(target), N / 2));
          grant(0, a);
          if (two) grant(1, b);
        };
        const auto print = [&](const char* op, int rc, const char* result) {
          std::printf("%c%c %s %s %d %s\n", a, b, cross ? "cross" : "in", op, rc, result);
          std::fflush(stdout);
        };
        for (const Op& op : writes) {
          prepare(0x77, 0x21);
          const int rc = op.run(q);
          check(cuStreamSynchronize(stream));
          grant(0, 'w');
          if (two) grant(1, 'w');
          unsigned char got[N];
          check(cuMemcpyDtoH(got, q, N / 2));
          if (here == N) check(cuMemcpyDtoH(got + N / 2, q + N / 2, N / 2));
          print(op.name, rc, state(got, here, 0x77, 0x21));
        }
        for (const Op& op : reads) {
          prepare(0x21, 0x77);
          const int rc = op.run(q);
          check(cuStreamSynchronize(stream));
          unsigned char got[N];
          check(cuMemcpyDtoH(got, plain, N));
          print(op.name, rc, state(std::strstr(op.name, "_src") ? got : out, N, 0x77, 0x21));
        }
      }
      if (two) check(cuMemUnmap(base + page, page));
    }
  }
  check(cuMemUnmap(base, page));
  check(cuMemAddressFree(base, 3 * page));
  check(cuMemRelease(handles[0]));
  check(cuMemRelease(handles[1]));
  check(cuMemFree(plain));
  check(cuStreamDestroy(stream));
  check(cuDevicePrimaryCtxRelease(dev));
}
