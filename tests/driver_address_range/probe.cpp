// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cstdio>
#include <cstdlib>

static void check(CUresult status) {
  if (status != CUDA_SUCCESS) {
    std::fprintf(stderr, "setup failed: %d\n", status);
    std::exit(2);
  }
}

static void query(const char* label, CUdeviceptr ptr, CUdeviceptr expected) {
  CUdeviceptr base = 17;
  size_t bytes = 23;
  auto status = cuMemGetAddressRange(&base, &bytes, ptr);
  std::printf("%s %d base_match=%d base_guard=%d zero_base=%d size=%zu\n",
              label, status, base == expected, base == 17, base == 0, bytes);
}

int main() {
  check(cuInit(0));
  CUdevice device;
  check(cuDeviceGet(&device, 0));
  CUcontext ctx;
  check(cuDevicePrimaryCtxRetain(&ctx, device));
  check(cuCtxSetCurrent(ctx));
  CUdeviceptr ptr;
  check(cuMemAlloc(&ptr, 8192));
  query("first", ptr, ptr);
  query("interior", ptr + 37, ptr);
  query("last", ptr + 8191, ptr);
  std::printf("optional %d\n", cuMemGetAddressRange(nullptr, nullptr, ptr));
  query("null", 0, ptr);
  int stack_object = 1;
  query("host", static_cast<CUdeviceptr>(reinterpret_cast<size_t>(&stack_object)), ptr);
  void* pinned = nullptr;
  check(cuMemHostAlloc(&pinned, 8192, 0));
  CUdeviceptr mapped;
  check(cuMemHostGetDevicePointer(&mapped, pinned, 0));
  query("pinned", mapped + 37, mapped);
  check(cuMemFreeHost(pinned));
  check(cuMemFree(ptr));
  query("freed", ptr, ptr);
  check(cuCtxSetCurrent(nullptr));
  check(cuDevicePrimaryCtxRelease(device));
}
