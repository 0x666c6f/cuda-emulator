// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

static void check(CUresult status) {
  if (status != CUDA_SUCCESS) {
    std::fprintf(stderr, "setup failed: %d\n", status);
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
  CUdeviceptr first, second;
  check(cuMemAddressReserve(&first, page, 0, 0, 0));
  check(cuMemAddressReserve(&second, page, 0, 0, 0));
  CUmemGenericAllocationHandle original;
  check(cuMemCreate(&original, page, &prop, 0));
  check(cuMemMap(first, page, 0, original, 0));
  CUmemAccessDesc access{prop.location, CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
  check(cuMemSetAccess(first, page, &access, 1));
  check(cuMemsetD8(first, 0x96, 1));
  check(cuMemRelease(original));

  unsigned char byte = 0;
  check(cuMemcpyDtoH(&byte, first, 1));
  std::printf("original_mapping_byte %u\n", unsigned(byte));
  CUmemGenericAllocationHandle retained = 0;
  auto result = cuMemRetainAllocationHandle(&retained, reinterpret_cast<void*>(uintptr_t(first + 57)));
  std::printf("retain_live_mapping %d same=%d\n", result, retained == original);
  if (result == CUDA_SUCCESS) {
    CUmemAllocationProp observed{};
    const auto properties = cuMemGetAllocationPropertiesFromHandle(&observed, retained);
    std::printf("properties %d match=%d\n", properties,
                observed.type == prop.type && observed.location.type == prop.location.type &&
                observed.location.id == prop.location.id);
    check(cuMemMap(second, page, 0, retained, 0));
    check(cuMemSetAccess(second, page, &access, 1));
    check(cuMemUnmap(first, page));
    check(cuMemRelease(retained));
    check(cuMemcpyDtoH(&byte, second, 1));
    std::printf("second_mapping_byte %u\n", unsigned(byte));
    const auto unmapped = cuMemRetainAllocationHandle(&retained, reinterpret_cast<void*>(uintptr_t(first)));
    std::printf("retain_unmapped %d\n", unmapped);
    const auto live = cuMemRetainAllocationHandle(&retained, reinterpret_cast<void*>(uintptr_t(second + 3)));
    std::printf("retain_second_mapping %d same=%d\n", live, retained == original);
    if (live == CUDA_SUCCESS) check(cuMemRelease(retained));
    check(cuMemUnmap(second, page));
  } else {
    check(cuMemUnmap(first, page));
  }
  check(cuMemAddressFree(first, page));
  check(cuMemAddressFree(second, page));
  check(cuCtxSetCurrent(nullptr));
  check(cuDevicePrimaryCtxRelease(dev));
}
