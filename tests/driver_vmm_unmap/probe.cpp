// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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

static CUdeviceptr base;
static CUmemGenericAllocationHandle a, b, c;

static void show(const char* name, int rc) {
  std::printf("%s %d ", name, rc);
  for (int i = 0; i < 6; ++i) {
    unsigned long long flags = 0;
    const CUresult got = cuMemGetAccess(&flags, &desc.location, base + i * page);
    std::putchar(got == CUDA_SUCCESS && flags == CU_MEM_ACCESS_FLAGS_PROT_READWRITE ? 'm' : '-');
  }
  std::putchar('\n');
  std::fflush(stdout);
}

static void map(int at, int pages, CUmemGenericAllocationHandle handle) {
  check(cuMemMap(base + at * page, pages * page, 0, handle, 0));
  check(cuMemSetAccess(base + at * page, pages * page, &desc, 1));
}

static void reset() {  // one call for each mapping, whether it is there or not
  (void)cuMemUnmap(base, page);
  (void)cuMemUnmap(base + page, page);
  (void)cuMemUnmap(base + 2 * page, 2 * page);
  map(0, 1, a);
  map(1, 1, b);
  map(2, 2, c);
}

int main() {
  const CUdevice dev = start();
  desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  a = create(1), b = create(1), c = create(2);
  check(cuMemAddressReserve(&base, 6 * page, 0, 0, 0));
  const auto unmap = [](const char* name, int at, int pages) { show(name, cuMemUnmap(base + at * page, pages * page)); };
  reset();
  show("start", 0);
  unmap("cut_tail", 1, 2);
  unmap("cut_head", 3, 2);
  unmap("half", 2, 1);
  unmap("pair", 1, 3);
  reset();
  unmap("into_hole", 2, 3);
  reset();
  unmap("whole_reservation", 0, 6);
  reset();
  unmap("hole_only", 4, 2);
  unmap("all_mapped", 0, 4);
  unmap("again", 0, 4);
  map(4, 1, a);
  unmap("hole_then_mapping", 3, 2);
  reset();
  show("null", cuMemUnmap(0, page));
  show("zero", cuMemUnmap(base, 0));
  show("wrap", cuMemUnmap(base, size_t(0) - page));
  CUdeviceptr gone;
  check(cuMemAddressReserve(&gone, page, 0, 0, 0));
  check(cuMemAddressFree(gone, page));
  show("unreserved", cuMemUnmap(gone, page));
  show("unaligned_ptr", cuMemUnmap(base + 4096, 4 * page));
  show("unaligned_size", cuMemUnmap(base, 4 * page - 4096));
  check(cuMemsetD8(base + page, 77, 1));
  unmap("last", 0, 4);
  map(0, 1, b);  // the bytes belong to the allocation, not to the mapping
  unsigned char byte = 0;
  check(cuMemcpyDtoH(&byte, base, 1));
  std::printf("remapped %u\n", unsigned(byte));
  check(cuMemUnmap(base, page));
  std::printf("free %d\n", cuMemAddressFree(base, 6 * page));
  check(cuMemRelease(a));
  check(cuMemRelease(b));
  check(cuMemRelease(c));
  check(cuDevicePrimaryCtxRelease(dev));
}
