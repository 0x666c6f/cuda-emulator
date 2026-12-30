// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <sys/mman.h>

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

constexpr size_t kPart = 65536;

static const char* output(unsigned long long value, const void* p) {
  return value == 0 ? "null" : value == reinterpret_cast<unsigned long long>(p) ? "same" : value == 5 ? "kept" : "other";
}

static void print(const char* name, const char* api, int registered, int unregistered, int pointer, const char* out, int flags_rc, unsigned flags) {
  std::printf("%s %s register %d unregister %d pointer %d %s flags %d ", name, api, registered, unregistered, pointer, out, flags_rc);
  std::printf(flags == 99 ? "kept\n" : "%u\n", flags);
  std::fflush(stdout);
}

static void show(const char* name, void* p) {
  int registered = cuMemHostRegister(p, kPart, 0);
  if (registered == 0) check(cuMemHostUnregister(p));
  int unregistered = cuMemHostUnregister(p);
  CUdeviceptr q = 5;
  int rc = cuMemHostGetDevicePointer(&q, p, 0);
  unsigned flags = 99;
  int flags_rc = cuMemHostGetFlags(&flags, p);
  print(name, "driver", registered, unregistered, rc, output(q, p), flags_rc, flags);
  registered = cudaHostRegister(p, kPart, 0);
  if (registered == 0) check(cudaHostUnregister(p));
  unregistered = cudaHostUnregister(p);
  void* r = reinterpret_cast<void*>(5);
  rc = cudaHostGetDevicePointer(&r, p, 0);
  flags = 99;
  flags_rc = cudaHostGetFlags(&flags, p);
  print(name, "runtime", registered, unregistered, rc, output(reinterpret_cast<unsigned long long>(r), p), flags_rc, flags);
}

int main() {
  const CUdevice dev = start();
  void* area = mmap(nullptr, 32 * kPart, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (area == MAP_FAILED) return 3;
  std::memset(area, 1, 32 * kPart);
  char* host = static_cast<char*>(area);
  CUdeviceptr device, managed, pooled, range;
  void* pinned;
  check(cuMemAlloc(&device, 4 * kPart));
  check(cuMemAllocManaged(&managed, 4 * kPart, CU_MEM_ATTACH_GLOBAL));
  check(cuMemHostAlloc(&pinned, 4 * kPart, 0));
  CUstream stream;
  check(cuStreamCreate(&stream, 0));
  check(cuMemAllocAsync(&pooled, 4 * kPart, stream));
  check(cuStreamSynchronize(stream));
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = dev;
  size_t page;
  check(cuMemGetAllocationGranularity(&page, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  CUmemGenericAllocationHandle handle;
  check(cuMemCreate(&handle, page, &prop, 0));
  check(cuMemAddressReserve(&range, 2 * page, 0, 0, 0));
  check(cuMemMap(range, page, 0, handle, 0));
  CUmemAccessDesc access{};
  access.location = prop.location;
  access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  check(cuMemSetAccess(range, page, &access, 1));
  check(cuMemHostRegister(host, 2 * kPart, 0));

  const auto at = [](CUdeviceptr q) { return reinterpret_cast<void*>(q); };
  show("device", at(device));
  show("device_inside", at(device + kPart));
  show("pool", at(pooled));
  show("managed", at(managed));
  show("managed_inside", at(managed + kPart));
  show("pinned", pinned);
  show("pinned_inside", static_cast<char*>(pinned) + kPart);
  show("mapped", at(range));
  show("reserved", at(range + page));
  show("registered_inside", host + kPart);
  show("host", host + 8 * kPart);

  for (unsigned flags = 0; flags < 4; ++flags) {  // PORTABLE and DEVICEMAP
    char* p = host + 16 * kPart;
    unsigned a = 99, b = 99;
    check(cuMemHostRegister(p, kPart, flags));
    const int first = cuMemHostGetFlags(&a, p);
    check(cuMemHostUnregister(p));
    check(cudaHostRegister(p, kPart, flags));
    const int second = cudaHostGetFlags(&b, p);
    check(cudaHostUnregister(p));
    std::printf("registered_%u driver %d %u runtime %d %u\n", flags, first, a, second, b);
  }
  CUdeviceptr q = 5;
  void* r = reinterpret_cast<void*>(5);
  int rc = cuMemHostGetDevicePointer(&q, nullptr, 0);
  const int rt = cudaHostGetDevicePointer(&r, nullptr, 0);
  std::printf("null driver %d %s runtime %d %s\n", rc, q == 0 ? "null" : "kept", rt, r ? "kept" : "null");
  std::printf("pointer_flag %d\n", cuMemHostGetDevicePointer(&q, host, 1));
  std::printf("runs_into_device %d\n", cuMemHostRegister(at(device + 2 * kPart), 4 * kPart, 0));
  check(cuMemHostGetDevicePointer(&q, host + 8 * kPart, 0));  // memory of the host that nobody registered, used by its device pointer
  rc = cuMemcpyDtoD(device, q, 16);
  unsigned char byte = 0;
  check(cuMemcpyDtoH(&byte, device, 1));
  std::printf("copy %d %d\n", rc, byte);
  const int inside = cuMemHostUnregister(host + 1), again = cuMemHostRegister(host, kPart, 0), gone = cuMemHostUnregister(host);
  const int twice = cuMemHostUnregister(host + kPart);
  std::printf("end %d %d %d %d %d\n", inside, again, gone, twice, cuMemFreeHost(pinned));

  check(cuMemUnmap(range, page));
  check(cuMemAddressFree(range, 2 * page));
  check(cuMemRelease(handle));
  for (const CUdeviceptr p : {device, managed, pooled}) check(cuMemFree(p));
  check(cuStreamDestroy(stream));
  munmap(area, 32 * kPart);
  check(cuDevicePrimaryCtxRelease(dev));
}
