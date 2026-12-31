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

static CUmemoryPool pool;

static bool wide(int a) {
  for (const int w : {1, 3, 4, 7, 11, 12, 14, 17, 18, 19, 20}) {
    if (a == w) return true;
  }
  return false;
}

static void value(int a, int rc, const unsigned char* bytes, CUdeviceptr base) {
  unsigned char kept[16];
  std::memset(kept, 0xAB, 16);
  const size_t size = wide(a) ? 8 : 4;
  unsigned long long v = 0;
  int small = 0;
  std::memcpy(&v, bytes, 8);
  std::memcpy(&small, bytes, 4);
  std::printf(" %d ", rc);
  if (std::memcmp(bytes, kept, 16) == 0) {
    std::printf("kept");
  } else if (std::memcmp(bytes + size, kept, 16 - size) != 0) {
    std::printf("wrong-size");
  } else if (size == 4) {
    std::printf("%d", small);
  } else if (v == 0) {
    std::printf("0");
  } else if (a == 7 || a == 20) {
    std::printf("id");
  } else if (a == 1 || a == 17) {
    std::printf("%s", a == 1 && v == reinterpret_cast<unsigned long long>(context) ? "context"
                      : a == 17 && v == reinterpret_cast<unsigned long long>(pool) ? "pool" : "other");
  } else if (a == 3 || a == 4 || a == 11 || a == 19) {
    std::printf("p%+lld", static_cast<long long>(v - base));
  } else {
    std::printf("%llu", v);
  }
}

static void show(const char* name, CUdeviceptr base, size_t offset) {
  const CUdeviceptr q = base + offset;
  for (int a = 1; a <= 21; ++a) {
    if (a == 5) continue;  // peer-to-peer tokens
    unsigned char one[16], list[16];
    std::memset(one, 0xAB, 16);
    std::memset(list, 0xAB, 16);
    CUpointer_attribute attribute = static_cast<CUpointer_attribute>(a);
    void* data = list;
    std::printf("%s %d", name, a);
    value(a, cuPointerGetAttribute(one, attribute, q), one, base);
    const int rc = cuPointerGetAttributes(1, &attribute, &data, q);
    std::printf(" list");
    value(a, rc, list, base);
    std::putchar('\n');
  }
  std::fflush(stdout);
}

static unsigned long long piece(CUdeviceptr q) {
  unsigned long long id = 0;
  check(cuPointerGetAttribute(&id, CU_POINTER_ATTRIBUTE_MEMORY_BLOCK_ID, q));
  return id;
}

int main() {
  const CUdevice dev = start();
  constexpr size_t M = 1 << 20, kSome = 4 * M + 1;
  CUdeviceptr small, large, managed, managed_large, pooled;
  void *pinned, *pinned_large;
  check(cuMemAlloc(&small, 64));  // the first of its kind, so at the start of a piece on GB10
  check(cuMemAlloc(&large, kSome));
  check(cuMemAllocManaged(&managed, 64, CU_MEM_ATTACH_GLOBAL));
  check(cuMemAllocManaged(&managed_large, kSome, CU_MEM_ATTACH_GLOBAL));
  check(cuMemHostAlloc(&pinned, 64, 0));
  check(cuMemHostAlloc(&pinned_large, kSome, 0));
  void* host = mmap(nullptr, M, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (host == MAP_FAILED) return 3;
  std::memset(host, 1, M);
  unsigned char* odd = static_cast<unsigned char*>(host) + 100;
  check(cuMemHostRegister(odd, 5000, 0));
  CUmemPoolProps props{};
  props.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
  props.handleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  props.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  props.location.id = dev;
  CUstream stream;
  check(cuStreamCreate(&stream, 0));
  check(cuMemPoolCreate(&pool, &props));
  check(cuMemAllocFromPoolAsync(&pooled, 40 * M, pool, stream));
  check(cuStreamSynchronize(stream));

  show("device", small, 0);
  show("device_inside", small, 7);
  show("device_large", large, 3 * M);
  show("managed", managed, 0);
  show("managed_large", managed_large, 3 * M);
  show("pinned", reinterpret_cast<CUdeviceptr>(pinned), 0);
  show("pinned_large", reinterpret_cast<CUdeviceptr>(pinned_large), 3 * M);
  show("registered", reinterpret_cast<CUdeviceptr>(odd), 9);
  show("pool_start", pooled, 5);
  show("pool_second_piece", pooled, 35 * M);
  const int same = piece(large) == piece(large + 3 * M), other = piece(large) == piece(managed_large);
  const int same_pool = piece(pooled) == piece(pooled + 31 * M), other_pool = piece(pooled) == piece(pooled + 35 * M);
  check(cuMemPoolDestroy(pool));
  show("pool_gone", pooled, 5);
  show("unknown", reinterpret_cast<CUdeviceptr>(host) + M / 2, 9);
  show("null", 0, 0);
  std::printf("pieces same_allocation %d other_allocation %d same_pool_piece %d other_pool_piece %d\n", same, other, same_pool, other_pool);

  check(cuMemFree(pooled));
  check(cuMemHostUnregister(odd));
  munmap(host, M);
  check(cuMemFreeHost(pinned));
  check(cuMemFreeHost(pinned_large));
  for (const CUdeviceptr q : {small, large, managed, managed_large}) check(cuMemFree(q));
  check(cuStreamDestroy(stream));
  check(cuDevicePrimaryCtxRelease(dev));
}
