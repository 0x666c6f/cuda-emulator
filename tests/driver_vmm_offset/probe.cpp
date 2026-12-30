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
  CUdeviceptr ptr, alias;
  check(cuMemAddressReserve(&ptr, 2 * page, 0, 0, 0));
  check(cuMemAddressReserve(&alias, 2 * page, 0, 0, 0));
  CUmemGenericAllocationHandle handle;
  check(cuMemCreate(&handle, 2 * page, &prop, 0));
  check(cuMemMap(ptr, 2 * page, 0, handle, 0));
  CUmemAccessDesc access{prop.location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
  check(cuMemSetAccess(ptr, 2 * page, &access, 1));
  check(cuMemsetD8(ptr, 43, 1));
  check(cuMemsetD8(ptr + page, 199, 1));
  const auto shifted = cuMemMap(alias, page, page, handle, 0);
  std::printf("aligned_offset %d\n", shifted);
  if (shifted == CUDA_SUCCESS) {
    check(cuMemSetAccess(alias, page, &access, 1));
    unsigned char byte = 0;
    check(cuMemcpyDtoH(&byte, alias, 1));
    std::printf("shifted_payload %u\n", unsigned(byte));
    check(cuMemUnmap(alias, page));
  }
  const auto prefix = cuMemMap(alias, page, 0, handle, 0);
  std::printf("prefix %d\n", prefix);
  if (prefix == CUDA_SUCCESS) check(cuMemUnmap(alias, page));
  const auto full = cuMemMap(alias, 2 * page, 0, handle, 0);
  std::printf("full %d\n", full);
  if (full == CUDA_SUCCESS) {
    check(cuMemSetAccess(alias, 2 * page, &access, 1));
    unsigned char a = 0, b = 0;
    check(cuMemcpyDtoH(&a, alias, 1));
    check(cuMemcpyDtoH(&b, alias + page, 1));
    std::printf("full_payload %u %u\n", unsigned(a), unsigned(b));
    check(cuMemUnmap(alias, 2 * page));
  }
  check(cuMemUnmap(ptr, 2 * page));
  check(cuMemRelease(handle));
  check(cuMemAddressFree(ptr, 2 * page));
  check(cuMemAddressFree(alias, 2 * page));
  check(cuCtxSetCurrent(nullptr));
  check(cuDevicePrimaryCtxRelease(dev));
}
