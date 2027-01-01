// SPDX-License-Identifier: Apache-2.0
// What an allocation is after its export and import, and which file
// descriptors and types an import takes. Bytes move only with copies of the
// API, inside mappings that may be written, and only for "probe bytes": right
// after the device wrote them, a GB10 may still give the old bytes of an import.
#include <cuda.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#define OK(x) do { if (const int e = static_cast<int>(x)) { printf("line %d: %d\n", __LINE__, e); exit(2); } } while (0)
constexpr size_t G = size_t{2} << 20;
using Handle = CUmemGenericAllocationHandle;
static const auto FD = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;

static int take(Handle* h, int fd, CUmemAllocationHandleType type = FD) {
  return cuMemImportFromShareableHandle(h, reinterpret_cast<void*>(static_cast<intptr_t>(fd)), type);
}
static void show(const char* name, Handle h) {
  CUmemAllocationProp p{};
  const int r = cuMemGetAllocationPropertiesFromHandle(&p, h);
  printf(" %s %d(%d %d %d %d %d)", name, r, p.type, p.requestedHandleTypes, p.location.type, p.location.id, p.win32HandleMetaData != nullptr);
}
static void writable(CUdeviceptr p, size_t size) {
  CUmemAccessDesc d{};
  d.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  OK(cuMemSetAccess(p, size, &d, 1));
  d.location.type = CU_MEM_LOCATION_TYPE_HOST;
  (void)cuMemSetAccess(p, size, &d, 1);  // for memory of the host on a GB10
}
static void bytes(const char* name, CUdeviceptr p) {
  unsigned char b[8] = {};
  const int r = cuMemcpyDtoH(b, p, 8);
  printf(" %s %d", name, r);
  for (int v : b) printf(" %x", v);
}

int main(int argc, char**) {
  const bool with_bytes = argc > 1;
  CUcontext ctx;
  CUdeviceptr V;
  OK(cuInit(0));
  OK(cuDevicePrimaryCtxRetain(&ctx, 0));
  OK(cuCtxSetCurrent(ctx));
  OK(cuMemAddressReserve(&V, 16 * G, 0, 0, 0));
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;

  for (size_t size : {G, 2 * G}) {
    prop.requestedHandleTypes = FD;
    Handle first, a, b, c;
    int fd = -1, again = -1;
    OK(cuMemCreate(&first, size, &prop, 0));
    OK(cuMemExportToShareableHandle(&fd, first, FD, 0));
    const CUdeviceptr W = V + 4 * G, X = V + 8 * G;
    OK(cuMemMap(W, size, 0, first, 0));
    writable(W, size);
    const unsigned char in[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    if (with_bytes) OK(cuMemcpyHtoD(W + size - 8, in, 8));
    OK(cuMemUnmap(W, size));

    printf("import %zx %d", size, take(&a, fd));
    printf(" %d", take(&b, fd));
    printf(" own %d%d%d", a != first, b != first, a != b);
    show("first", first);
    show("a", a);
    show("b", b);
    printf(" export %d", cuMemExportToShareableHandle(&again, a, FD, 0));
    printf(" %d\n", again);

    printf("map %zx %d", size, cuMemMap(X, size, 0, a, 1));
    printf(" %d", cuMemMap(X, size, 0, a, 0));
    writable(X, size);
    if (with_bytes) bytes("bytes", X + size - 8);
    OK(cuMemRetainAllocationHandle(&c, reinterpret_cast<void*>(X)));
    printf(" retained %d", c == a);
    show("c", c);
    OK(cuMemRelease(c));
    OK(cuMemUnmap(X, size));
    printf("\n");

    // the descriptor alone keeps the memory
    OK(cuMemRelease(first));
    printf("first_gone %zx %d", size, take(&c, fd));
    show("c", c);
    for (Handle h : {a, b, c}) OK(cuMemRelease(h));
    const int copy = dup(fd);
    close(fd);
    printf(" all_gone %d", take(&c, copy));
    show("c", c);
    OK(cuMemMap(X, size, 0, c, 0));
    writable(X, size);
    if (with_bytes) bytes("bytes", X + size - 8);
    OK(cuMemUnmap(X, size));
    OK(cuMemRelease(c));
    close(copy);
    printf("\n");
  }

  Handle h, out = 5, plain;
  int fd = -1, pipes[2];
  OK(cuMemCreate(&h, G, &prop, 0));
  OK(cuMemExportToShareableHandle(&fd, h, FD, 0));
  const int null = open("/dev/null", O_RDWR), memory = memfd_create("memory", 0), closed = dup(null);
  OK(ftruncate(memory, G));
  OK(pipe(pipes));
  close(closed);
  printf("descriptor");
  for (int bad : {-1, null, memory, pipes[0], closed}) printf(" %d", take(&out, bad));
  printf(" kept %d\n", out == 5);
  printf("type");
  for (int type : {0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 32}) {
    const auto t = static_cast<CUmemAllocationHandleType>(type);
    const int r = take(&out, fd, t);
    printf(" %d/%d/%d", r, take(&out, -1, t), take(nullptr, fd, t));
    if (!r) OK(cuMemRelease(out));
  }
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;
  OK(cuMemCreate(&plain, G, &prop, 0));
  int none = 7;
  printf("\nnot_shared %d", cuMemExportToShareableHandle(&none, plain, FD, 0));
  printf(" %d\n", none);
  return 0;
}
