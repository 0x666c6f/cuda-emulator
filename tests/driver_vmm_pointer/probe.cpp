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

static CUmemGenericAllocationHandle create(size_t pages, CUmemAllocationHandleType shared = CU_MEM_HANDLE_TYPE_NONE) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location = desc.location;
  prop.requestedHandleTypes = shared;
  check(cuMemGetAllocationGranularity(&page, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  CUmemGenericAllocationHandle handle;
  check(cuMemCreate(&handle, pages * page, &prop, 0));
  return handle;
}

static CUdeviceptr base;

static void text(unsigned long long value) {
  const bool inside = value >= base && value < base + 6 * page;
  std::printf(inside ? " p+%llu" : " %llu", inside ? value - base : value);
}

static bool wide(int a) {
  for (const int w : {1, 3, 4, 7, 11, 12, 14, 17, 18, 19, 20}) {
    if (a == w) return true;
  }
  return false;
}

static void value(int a, int rc, const unsigned char* bytes) {
  static const unsigned char kept[16] = {0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB, 0xAB};
  std::printf(" %d", rc);
  const size_t size = wide(a) ? 8 : 4;
  unsigned long long v = 0;
  int small = 0;
  std::memcpy(&v, bytes, 8);
  std::memcpy(&small, bytes, 4);
  if (std::memcmp(bytes, kept, 16) == 0) {
    std::printf(" kept");
  } else if (std::memcmp(bytes + size, kept, 16 - size) != 0) {
    std::printf(" wrong-size");
  } else if ((a == 7 || a == 20) && v != 0) {
    std::printf(" id");
  } else if (size == 8) {
    text(v);
  } else {
    std::printf(" %d", small);
  }
}

static void show(const char* name, CUdeviceptr q) {
  CUdeviceptr start = 1;
  size_t size = 1;
  int rc = cuMemGetAddressRange(&start, &size, q);
  std::printf("%s range %d", name, rc);
  text(start);
  std::printf(" %zu\n", size);
  for (int a = 1; a <= 21; ++a) {
    if (a == 5) continue;  // peer-to-peer tokens
    unsigned char one[16], list[16];
    std::memset(one, 0xAB, 16);
    std::memset(list, 0xAB, 16);
    CUpointer_attribute attribute = static_cast<CUpointer_attribute>(a);
    void* data = list;
    std::printf("%s %d", name, a);
    value(a, cuPointerGetAttribute(one, attribute, q), one);
    rc = cuPointerGetAttributes(1, &attribute, &data, q);
    std::printf(" list");
    value(a, rc, list);
    std::putchar('\n');
  }
  unsigned on = 1;
  std::printf("%s sync %d\n", name, cuPointerSetAttribute(&on, CU_POINTER_ATTRIBUTE_SYNC_MEMOPS, q));
  cudaPointerAttributes attributes;
  check(cudaPointerGetAttributes(&attributes, reinterpret_cast<void*>(q)));
  std::printf("%s runtime %d %d", name, attributes.type, attributes.device);
  text(reinterpret_cast<CUdeviceptr>(attributes.devicePointer));
  text(reinterpret_cast<CUdeviceptr>(attributes.hostPointer));
  std::putchar('\n');
  std::fflush(stdout);
}

static unsigned long long id(CUpointer_attribute attribute, CUdeviceptr q) {
  unsigned long long v = 0;
  check(cuPointerGetAttribute(&v, attribute, q));
  return v;
}

static void map(int at, int pages, CUmemGenericAllocationHandle handle, CUmemAccess_flags access) {
  check(cuMemMap(base + at * page, pages * page, 0, handle, 0));
  desc.flags = access;
  check(cuMemSetAccess(base + at * page, pages * page, &desc, 1));
}

int main() {
  const CUdevice dev = start();
  const auto a = create(1), b = create(1), c = create(2, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
  check(cuMemAddressReserve(&base, 6 * page, 0, 0, 0));
  check(cuMemMap(base + page, page, 0, a, 0));
  map(2, 1, b, CU_MEM_ACCESS_FLAGS_PROT_READ);
  map(3, 2, c, CU_MEM_ACCESS_FLAGS_PROT_READWRITE);
  show("hole", base + 5);
  show("none", base + page + 5);
  show("read", base + 2 * page + 5);
  show("write", base + 4 * page + 5);
  show("end", base + 5 * page + 5);

  map(5, 1, b, CU_MEM_ACCESS_FLAGS_PROT_READWRITE);  // a second mapping of b
  CUdeviceptr plain;
  check(cuMemAlloc(&plain, 64));
  const CUpointer_attribute kinds[2] = {CU_POINTER_ATTRIBUTE_BUFFER_ID, CU_POINTER_ATTRIBUTE_MEMORY_BLOCK_ID};
  unsigned long long before[2];
  int results[2][5];
  for (int k = 0; k < 2; ++k) {
    before[k] = id(kinds[k], base + 2 * page);
    results[k][0] = before[k] == id(kinds[k], base + 2 * page + 77);
    results[k][1] = before[k] == id(kinds[k], base + 3 * page);
    results[k][2] = before[k] == id(kinds[k], base + 5 * page);
    unsigned long long v = 0;  // block ids of cuMemAlloc are not part of this test when they are not supported
    const int rc = cuPointerGetAttribute(&v, kinds[k], plain);
    results[k][3] = rc == CUDA_SUCCESS && v == before[k];
  }
  check(cuMemUnmap(base + 2 * page, page));
  map(2, 1, b, CU_MEM_ACCESS_FLAGS_PROT_READ);
  for (int k = 0; k < 2; ++k) {
    results[k][4] = before[k] == id(kinds[k], base + 2 * page);
    std::printf("%s inside %d other %d same_allocation %d plain %d after_remap %d\n", k ? "block" : "buffer", results[k][0], results[k][1],
                results[k][2], results[k][3], results[k][4]);
  }
  check(cuMemFree(plain));
  for (const int i : {1, 2, 5}) check(cuMemUnmap(base + i * page, page));
  check(cuMemUnmap(base + 3 * page, 2 * page));
  check(cuMemAddressFree(base, 6 * page));
  check(cuMemRelease(a));
  check(cuMemRelease(b));
  check(cuMemRelease(c));
  check(cuDevicePrimaryCtxRelease(dev));
}
