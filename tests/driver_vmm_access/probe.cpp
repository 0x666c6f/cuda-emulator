// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>
#include <cstdlib>

static void check(CUresult rc) {
  if (rc != CUDA_SUCCESS) {
    std::fprintf(stderr, "setup failed: %d\n", rc);
    std::exit(2);
  }
}

static void show(const char* label, CUdeviceptr ptr, size_t page, const CUmemLocation& loc, CUresult status) {
  unsigned long long first = 27, second = 27;
  check(cuMemGetAccess(&first, &loc, ptr));
  check(cuMemGetAccess(&second, &loc, ptr + page));
  std::printf("%s %d %llu %llu\n", label, status, first, second);
}

int main() {
  check(cuInit(0));
  CUdevice dev;
  check(cuDeviceGet(&dev, 0));
  CUcontext ctx;
  check(cuDevicePrimaryCtxRetain(&ctx, dev));
  check(cuCtxSetCurrent(ctx));
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, dev};
  size_t page;
  check(cuMemGetAllocationGranularity(&page, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  CUdeviceptr ptr;
  check(cuMemAddressReserve(&ptr, 3 * page, 0, 0, 0));
  CUmemGenericAllocationHandle handle;
  check(cuMemCreate(&handle, 2 * page, &prop, 0));
  check(cuMemMap(ptr, 2 * page, 0, handle, 0));
  CUmemAccessDesc access{prop.location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
  show("partial_initial_write", ptr, page, prop.location, cuMemSetAccess(ptr, page, &access, 1));
  check(cuMemSetAccess(ptr, 2 * page, &access, 1));
  check(cuMemsetD8(ptr, 61, 1));
  check(cuMemsetD8(ptr + page, 173, 1));
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READ;
  show("first_half", ptr, page, prop.location, cuMemSetAccess(ptr, page, &access, 1));
  show("second_half", ptr, page, prop.location, cuMemSetAccess(ptr + page, page, &access, 1));
  show("whole_read_only", ptr, page, prop.location, cuMemSetAccess(ptr, 2 * page, &access, 1));
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  show("extends_into_hole", ptr, page, prop.location, cuMemSetAccess(ptr, 3 * page, &access, 1));
  show("whole_mapping", ptr, page, prop.location, cuMemSetAccess(ptr, 2 * page, &access, 1));
  unsigned char first = 0, second = 0;
  check(cuMemcpyDtoH(&first, ptr, 1));
  check(cuMemcpyDtoH(&second, ptr + page, 1));
  std::printf("payload %u %u\n", unsigned(first), unsigned(second));
  check(cuMemUnmap(ptr, 2 * page));
  check(cuMemRelease(handle));
  check(cuMemAddressFree(ptr, 3 * page));
  check(cuCtxSetCurrent(nullptr));
  check(cuDevicePrimaryCtxRelease(dev));
}
