// SPDX-License-Identifier: Apache-2.0
// Results of the virtual memory calls for wrong and unusual arguments. No
// memory is read or written.
#include <cuda.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define OK(x) do { if (const int e = static_cast<int>(x)) { printf("line %d: %d\n", __LINE__, e); exit(2); } } while (0)
constexpr size_t G = size_t{2} << 20;
constexpr size_t S = 2 * G;

static CUmemLocation at(int type, int id) {
  CUmemLocation l{};
  l.type = static_cast<CUmemLocationType>(type);
  l.id = id;
  return l;
}
static CUmemAccessDesc access(int type, int id, int flags) {
  CUmemAccessDesc d{};
  d.location = at(type, id);
  d.flags = static_cast<CUmemAccess_flags>(flags);
  return d;
}
static CUmemAllocationProp prop(int loc, int id, int type = 1, int handles = 0) {
  CUmemAllocationProp p{};
  p.type = static_cast<CUmemAllocationType>(type);
  p.requestedHandleTypes = static_cast<CUmemAllocationHandleType>(handles);
  p.location = at(loc, id);
  return p;
}
static void create(size_t size, CUmemAllocationProp p, unsigned long long flags = 0) {
  CUmemGenericAllocationHandle h = 5;
  const int r = cuMemCreate(&h, size, &p, flags);
  printf(" %d%s", r, r && h != 5 ? "!" : "");
  if (!r) OK(cuMemRelease(h));
}

int main() {
  CUcontext ctx;
  OK(cuInit(0));
  OK(cuDevicePrimaryCtxRetain(&ctx, 0));
  OK(cuCtxSetCurrent(ctx));
  // V: reserved, W: mapped inside V, gone: no longer reserved
  CUdeviceptr V, W, gone;
  OK(cuMemAddressReserve(&V, 8 * G, 0, 0, 0));
  OK(cuMemAddressReserve(&gone, 8 * G, 0, 0, 0));
  OK(cuMemAddressFree(gone, 8 * G));
  W = V + 4 * G;
  CUmemAllocationProp good = prop(1, 0);
  CUmemGenericAllocationHandle mapped, handle;
  OK(cuMemCreate(&mapped, S, &good, 0));
  OK(cuMemCreate(&handle, S, &good, 0));
  OK(cuMemMap(W, S, 0, mapped, 0));

  const CUdeviceptr to[] = {V, V + 1, V + 4096, W, W + G, W - G, gone, 0};
  for (int p = 0; p < 8; ++p) {
    for (size_t size : {S, size_t{0}, G, S + 1, 2 * S}) {
      printf("map %d %zx", p, size);
      for (size_t offset : {size_t{0}, size_t{1}, G}) {
        for (int bad = 0; bad < 3; ++bad) {
          const int r = cuMemMap(to[p], size, offset, bad == 1 ? 0 : handle, bad == 2);
          printf(" %d", r);
          if (!r) OK(cuMemUnmap(to[p], size));
        }
      }
      printf("\n");
    }
  }

  const CUmemAccessDesc d[] = {access(1, 0, 3), access(1, 0, 1), access(1, 0, 0), access(1, 0, 2), access(1, 7, 3), access(1, -1, 3), access(0, 0, 3),
                               access(99, 0, 3), access(4, 0, 3), access(2, 0, 3), access(2, 7, 1), access(2, 0, 2), access(3, 0, 3), access(3, 7, 1), access(2, 0, 0), access(3, 7, 0)};
  const int n = sizeof d / sizeof *d;
  auto set = [&](const std::vector<CUmemAccessDesc>& list, CUdeviceptr ptr) {
    OK(cuMemSetAccess(W, S, d, 1));
    unsigned long long now = 9;
    const int r = cuMemSetAccess(ptr, S, list.data(), list.size());
    OK(cuMemGetAccess(&now, &d[0].location, W));
    printf(" %d/%llu", r, now);
  };
  for (int i = 0; i < n; ++i) {
    printf("set %d", i);
    set({d[i]}, W);
    set({d[i]}, V);
    for (int j = 0; j < n; ++j) set({d[i], d[j]}, W);
    printf("\n");
  }
  for (int i : {0, 1, 9}) {
    printf("set3 %d", i);
    for (int j : {0, 1, 9}) for (int k : {0, 1, 9}) set({d[i], d[j], d[k]}, W);
    printf("\n");
  }

  // two mappings in one range
  OK(cuMemMap(W + S, S, 0, handle, 0));
  for (int i : {0, 1, 9, 14}) {
    printf("two %d", i);
    for (int j : {0, 1, 9, 14}) {
      const CUmemAccessDesc list[] = {d[i], d[j]};
      unsigned long long now[2] = {9, 9};
      OK(cuMemSetAccess(W, 2 * S, &d[2], 1));
      const int r = cuMemSetAccess(W, 2 * S, list, 2);
      for (int k = 0; k < 2; ++k) OK(cuMemGetAccess(&now[k], &d[0].location, W + k * S));
      printf(" %d/%llu/%llu", r, now[0], now[1]);
    }
    printf("\n");
  }
  OK(cuMemUnmap(W + S, S));

  for (int a = 0; a < 3; ++a) {
    OK(cuMemSetAccess(W, S, &d[a], 1));
    for (int type : {0, 1, 2, 3, 4, 99}) {
      printf("get %d %d", a, type);
      for (int id : {0, -1, 7}) {
        for (CUdeviceptr p : {W, W + S - 1, V, gone, CUdeviceptr{0}}) {
          unsigned long long f = 9;
          const CUmemLocation l = at(type, id);
          const int r = cuMemGetAccess(&f, &l, p);
          printf(" %d/%llu", r, f);
        }
      }
      printf("\n");
    }
  }

  auto reserve = [](size_t align) {
    CUdeviceptr p = 5;
    const int r = cuMemAddressReserve(&p, G, align, 0, 0);
    printf(" %d%s", r, r && p != 5 ? "!" : !r && p % (align > G ? align : G) ? "?" : "");
    if (!r) OK(cuMemAddressFree(p, G));
  };
  printf("align");
  for (int bit = 0; bit < 64; ++bit) if (bit <= 40 || bit >= 47) reserve(size_t{1} << bit);
  printf("\nalign odd");
  for (size_t x : {size_t{3}, G - 1, G + 1, 3 * G, (size_t{1} << 47) + 1, ~size_t{0}}) reserve(x);
  printf("\n");

  for (int type : {0, 1, 2, 3, 4, 99}) {
    printf("create %d", type);
    for (int id : {0, -1, 7}) {
      if (type == 2 || (type == 3 && id == 0)) continue;  // host memory works
      for (int kind : {1, 0, 2}) for (int handles : {0, 4}) for (size_t size : {G, G + 1}) for (int flags : {0, 1}) create(size, prop(type, id, kind, handles), flags);
    }
    printf("\n");
  }
  printf("handles");
  for (int h = 0; h < 34; ++h) create(G, prop(1, 0, 1, h));
  printf("\nsize");
  for (size_t size : {size_t{0}, G, size_t{1} << 50}) create(size, good);
  printf("\n");

  for (int type : {0, 1, 2, 99}) {
    printf("granularity %d", type);
    for (int kind : {0, 1, 2}) for (int id : {0, -1, 7}) for (int option : {-1, 0, 1, 2}) {
      const CUmemAllocationProp p = prop(type, id, kind);
      size_t g = 5;
      const int r = cuMemGetAllocationGranularity(&g, &p, static_cast<CUmemAllocationGranularity_flags>(option));
      printf(" %d/%zx", r, g);
    }
    printf("\n");
  }
  return 0;
}
