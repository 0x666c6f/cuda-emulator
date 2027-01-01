// GB10 probe: 3D in-bounds misaligned-X surface accesses (3x2x3 uint32_t, x = 5 bytes, y = 1, z = 1) and the memory
// after each one, observed from a process that survives the fault.
//
// The parent owns shareable device memory (cuMemCreate, POSIX FD) and keeps its context. It fills a prefix guard
// (0xE5), the array window (0x00) and a suffix guard (0x5E). For each case it
//   1. runs a "seed" child: maps a 3D array with surface load/store onto the window, seeds the 18 texels with the
//      fixture's words (surf3Dwrite, Trap, aligned) and prints them read back with cudaMemcpy3D;
//   2. snapshots every byte of the allocation (S0);
//   3. runs a "case" child on the same window: one access, then cudaGetLastError and cudaDeviceSynchronize;
//   4. snapshots again (S1) and reports the bytes that differ and whether the guards hold.
// The mapping path is external memory (opaque FD) or, if that import is refused, a deferred-mapping array bound
// with cuMemMapArrayAsync; the path used is printed.
#include <cuda.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int kWidth = 3, kHeight = 2, kDepth = 3, kCells = kWidth * kHeight * kDepth, kStep = 4;
constexpr int kAlignedXBytes = 4, kMisalignedXBytes = 5, kValidY = 1, kValidZ = 1;
constexpr uint32_t kWriteValue = 0xC0DE0321u;
constexpr uint8_t kPrefix = 0xE5u, kSuffix = 0x5Eu;
const char* const kCases[] = {"misaligned_write_explicit", "misaligned_write_default", "misaligned_read_ptr_explicit",
                              "misaligned_read_ptr_default", "misaligned_read_val_explicit", "misaligned_read_val_default",
                              "misaligned_clamp_write", "misaligned_zero_read", "aligned_control_write",
                              "aligned_control_read"};

__host__ __device__ constexpr uint32_t seed_word(int x, int y, int z) {
  return 0xB9000000u | (uint32_t(z) << 16) | (uint32_t(y) << 8) | uint32_t(x);
}

#define DRV(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_ = ""; cuGetErrorName(r_, &s_); \
  std::printf("error %s = %d %s\n", #x, int(r_), s_); std::fflush(stdout); std::exit(9); } } while (0)
#define RT(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("error %s = %d %s\n", #x, int(e_), \
  cudaGetErrorName(e_)); std::fflush(stdout); std::exit(9); } } while (0)

__global__ void seed_kernel(cudaSurfaceObject_t s) {
  if (threadIdx.x | blockIdx.x) return;
  for (int z = 0; z < kDepth; ++z)
    for (int y = 0; y < kHeight; ++y)
      for (int x = 0; x < kWidth; ++x) surf3Dwrite(seed_word(x, y, z), s, x * kStep, y, z, cudaBoundaryModeTrap);
}

__global__ void case_kernel(cudaSurfaceObject_t s, int c, uint32_t* out) {
  if (threadIdx.x | blockIdx.x) return;
  uint32_t v = 0xCAFEBABEu;
  switch (c) {
    case 0: surf3Dwrite(kWriteValue, s, kMisalignedXBytes, kValidY, kValidZ, cudaBoundaryModeTrap); break;
    case 1: surf3Dwrite(kWriteValue, s, kMisalignedXBytes, kValidY, kValidZ); break;
    case 2: surf3Dread(&v, s, kMisalignedXBytes, kValidY, kValidZ, cudaBoundaryModeTrap); *out = v; break;
    case 3: surf3Dread(&v, s, kMisalignedXBytes, kValidY, kValidZ); *out = v; break;
    case 4: *out = surf3Dread<uint32_t>(s, kMisalignedXBytes, kValidY, kValidZ, cudaBoundaryModeTrap); break;
    case 5: *out = surf3Dread<uint32_t>(s, kMisalignedXBytes, kValidY, kValidZ); break;
    case 6: surf3Dwrite(kWriteValue, s, kMisalignedXBytes, kValidY, kValidZ, cudaBoundaryModeClamp); break;
    case 7: surf3Dread(&v, s, kMisalignedXBytes, kValidY, kValidZ, cudaBoundaryModeZero); *out = v; break;
    case 8: surf3Dwrite(kWriteValue, s, kAlignedXBytes, kValidY, kValidZ, cudaBoundaryModeTrap); break;
    case 9: *out = surf3Dread<uint32_t>(s, kAlignedXBytes, kValidY, kValidZ, cudaBoundaryModeTrap); break;
  }
}

cudaChannelFormatDesc desc() { return cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned); }

// Child: map the array onto the window [offset, offset + bytes) of the parent's memory (FD), by the given path.
cudaArray_t map_array(int fd, size_t size, size_t offset, int path) {
  if (path == 0) {
    cudaExternalMemoryHandleDesc h{};
    h.type = cudaExternalMemoryHandleTypeOpaqueFd;
    h.handle.fd = fd;
    h.size = size;
    cudaExternalMemory_t ext{};
    cudaError_t e = cudaImportExternalMemory(&ext, &h);
    if (e != cudaSuccess) { std::printf("path external import refused: %d %s\n", int(e), cudaGetErrorName(e)); std::exit(20); }
    cudaExternalMemoryMipmappedArrayDesc m{};
    m.offset = offset;
    m.formatDesc = desc();
    m.extent = make_cudaExtent(kWidth, kHeight, kDepth);
    m.flags = cudaArraySurfaceLoadStore;
    m.numLevels = 1;
    cudaMipmappedArray_t mm{};
    e = cudaExternalMemoryGetMappedMipmappedArray(&mm, ext, &m);
    if (e != cudaSuccess) { std::printf("path external map refused: %d %s\n", int(e), cudaGetErrorName(e)); std::exit(20); }
    cudaArray_t a{};
    RT(cudaGetMipmappedArrayLevel(&a, mm, 0));
    return a;
  }
  CUmemGenericAllocationHandle h{};
  DRV(cuMemImportFromShareableHandle(&h, (void*)(uintptr_t)fd, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
  cudaArray_t a{};
  RT(cudaMalloc3DArray(&a, &(const cudaChannelFormatDesc&)desc(), make_cudaExtent(kWidth, kHeight, kDepth),
                       cudaArraySurfaceLoadStore | cudaArrayDeferredMapping));
  cudaArrayMemoryRequirements req{};
  RT(cudaArrayGetMemoryRequirements(&req, a, 0));
  CUarrayMapInfo info{};
  info.resourceType = CU_RESOURCE_TYPE_ARRAY;
  info.resource.array = (CUarray)a;
  info.subresourceType = CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_MIPTAIL;
  info.subresource.miptail.offset = 0;
  info.subresource.miptail.size = req.size;
  info.memOperationType = CU_MEM_OPERATION_TYPE_MAP;
  info.memHandleType = CU_MEM_HANDLE_TYPE_GENERIC;
  info.memHandle.memHandle = h;
  info.offset = offset;
  info.deviceBitMask = 1;
  DRV(cuMemMapArrayAsync(&info, 1, 0));
  RT(cudaDeviceSynchronize());
  return a;
}

int child(const char* what, int fd, size_t size, size_t offset, int path) {
  RT(cudaSetDevice(0));
  cudaArray_t a = map_array(fd, size, offset, path);
  cudaResourceDesc r{};
  r.resType = cudaResourceTypeArray;
  r.res.array.array = a;
  cudaSurfaceObject_t s{};
  RT(cudaCreateSurfaceObject(&s, &r));
  if (!std::strcmp(what, "seed")) {
    seed_kernel<<<1, 32>>>(s);
    RT(cudaGetLastError());
    RT(cudaDeviceSynchronize());
    uint32_t words[kCells];
    cudaMemcpy3DParms p{};
    p.srcArray = a;
    p.dstPtr = make_cudaPitchedPtr(words, kWidth * kStep, kWidth, kHeight);
    p.extent = make_cudaExtent(kWidth, kHeight, kDepth);
    p.kind = cudaMemcpyDeviceToHost;
    RT(cudaMemcpy3D(&p));
    std::printf("seed payload=");
    for (int i = 0; i < kCells; ++i) std::printf("%s%08x", i ? "," : "", words[i]);
    std::printf("\n");
    return 0;
  }
  const int c = std::atoi(what);
  uint32_t* out{};
  RT(cudaMalloc(&out, 4));
  const uint32_t init = 0xCAFEBABEu;
  RT(cudaMemcpy(out, &init, 4, cudaMemcpyHostToDevice));
  case_kernel<<<1, 32>>>(s, c, out);
  const cudaError_t launch = cudaGetLastError(), sync = cudaDeviceSynchronize();
  std::printf("case=%s launch_err=%d sync_err=%d sync_name=%s", kCases[c], int(launch), int(sync), cudaGetErrorName(sync));
  if (sync == cudaSuccess) {
    uint32_t v = 0;
    RT(cudaMemcpy(&v, out, 4, cudaMemcpyDeviceToHost));
    std::printf(" out=%08x", v);
  }
  std::printf("\n");
  return sync == cudaSuccess ? 0 : 70;
}

int spawn(const char* self, const std::string& what, int fd, size_t size, size_t offset, int path) {
  std::fflush(stdout);
  const int copy = dup(fd);   // the import takes the descriptor
  const pid_t pid = fork();
  if (pid == 0) {
    fcntl(copy, F_SETFD, 0);
    const std::string a[] = {what, std::to_string(copy), std::to_string(size), std::to_string(offset), std::to_string(path)};
    execl(self, self, "child", a[0].c_str(), a[1].c_str(), a[2].c_str(), a[3].c_str(), a[4].c_str(), (char*)nullptr);
    _exit(127);
  }
  close(copy);
  int status = 0;
  waitpid(pid, &status, 0);
  return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 7 && !std::strcmp(argv[1], "child"))
    return child(argv[2], std::atoi(argv[3]), std::strtoull(argv[4], nullptr, 10), std::strtoull(argv[5], nullptr, 10), std::atoi(argv[6]));
  // The parent: no CUDA before its children have their own processes? The parent keeps its context throughout.
  RT(cudaSetDevice(0));
  RT(cudaFree(nullptr));
  int drv = 0, rtv = 0;
  cudaDriverGetVersion(&drv);
  cudaRuntimeGetVersion(&rtv);
  cudaDeviceProp prop{};
  RT(cudaGetDeviceProperties(&prop, 0));
  std::printf("device=%s cc=%d.%d driver_api=%d runtime=%d\n", prop.name, prop.major, prop.minor, drv, rtv);
  cudaArray_t probe{};
  RT(cudaMalloc3DArray(&probe, &(const cudaChannelFormatDesc&)desc(), make_cudaExtent(kWidth, kHeight, kDepth),
                       cudaArraySurfaceLoadStore | cudaArrayDeferredMapping));
  cudaArrayMemoryRequirements req{};
  RT(cudaArrayGetMemoryRequirements(&req, probe, 0));
  RT(cudaFreeArray(probe));
  CUmemAllocationProp ap{};
  ap.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  ap.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  ap.location.id = 0;
  ap.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  size_t gran = 0;
  DRV(cuMemGetAllocationGranularity(&gran, &ap, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
  const size_t align = req.alignment ? req.alignment : 65536;
  const size_t offset = ((65536 + align - 1) / align) * align, window = req.size;
  size_t size = gran;
  while (size < offset + window + 65536) size += gran;
  std::printf("array_requirements size=%zu alignment=%zu granularity=%zu allocation=%zu window_offset=%zu\n", req.size,
              req.alignment, gran, size, offset);
  CUmemGenericAllocationHandle h{};
  DRV(cuMemCreate(&h, size, &ap, 0));
  int fd = -1;
  DRV(cuMemExportToShareableHandle(&fd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
  CUdeviceptr va{};
  DRV(cuMemAddressReserve(&va, size, 0, 0, 0));
  DRV(cuMemMap(va, size, 0, h, 0));
  CUmemAccessDesc acc{};
  acc.location = ap.location;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  DRV(cuMemSetAccess(va, size, &acc, 1));
  std::vector<uint8_t> s0(size), s1(size);
  auto fill = [&] {
    DRV(cuMemsetD8(va, kPrefix, offset));
    DRV(cuMemsetD8(va + offset, 0, window));
    DRV(cuMemsetD8(va + offset + window, kSuffix, size - offset - window));
    DRV(cuCtxSynchronize());
  };
  auto snap = [&](std::vector<uint8_t>& v) { DRV(cuMemcpyDtoH(v.data(), va, size)); };
  auto guards = [&](const std::vector<uint8_t>& v) {
    for (size_t i = 0; i < offset; ++i) if (v[i] != kPrefix) return false;
    for (size_t i = offset + window; i < size; ++i) if (v[i] != kSuffix) return false;
    return true;
  };
  // Choose the mapping path with a seed: its words must appear in the parent's bytes.
  int path = -1;
  for (int p = 0; p < 2 && path < 0; ++p) {
    fill();
    const int rc = spawn(argv[0], "seed", fd, size, offset, p);
    snap(s0);
    int found = 0;
    for (int i = 0; i < kCells; ++i) {
      const uint32_t w = seed_word(i % kWidth, (i / kWidth) % kHeight, i / (kWidth * kHeight));
      for (size_t b = offset; b + 4 <= offset + window; b += 4)
        if (!std::memcmp(&s0[b], &w, 4)) { ++found; break; }
    }
    std::printf("path=%s seed_exit=%d seed_words_visible_to_parent=%d/18 guards_intact=%d\n", p ? "deferred_mapping" : "external_memory",
                rc, found, int(guards(s0)));
    if (rc == 0 && found == kCells && guards(s0)) path = p;
  }
  if (path < 0) { std::printf("no mapping path shares the array with the parent: nothing observable\n"); return 8; }
  std::printf("layout:");
  for (int i = 0; i < kCells; ++i) {
    const uint32_t w = seed_word(i % kWidth, (i / kWidth) % kHeight, i / (kWidth * kHeight));
    for (size_t b = offset; b + 4 <= offset + window; b += 4)
      if (!std::memcmp(&s0[b], &w, 4)) { std::printf(" %d@%zu", i, b - offset); break; }
  }
  std::printf("\n");
  for (int c = 0; c < int(sizeof kCases / sizeof *kCases); ++c) {
    fill();
    const int seed = spawn(argv[0], "seed", fd, size, offset, path);
    snap(s0);
    const int rc = spawn(argv[0], std::to_string(c), fd, size, offset, path);
    snap(s1);
    size_t diff = 0, first = 0;
    for (size_t i = 0; i < size; ++i) if (s0[i] != s1[i]) { if (!diff) first = i; ++diff; }
    std::printf("observe case=%s seed_exit=%d case_exit=%d bytes_changed=%zu", kCases[c], seed, rc, diff);
    if (diff) {
      std::printf(" first_changed_window_offset=%lld bytes=", (long long)first - (long long)offset);
      for (size_t i = first; i < first + 8 && i < size; ++i) std::printf("%02x>%02x ", s0[i], s1[i]);
    }
    std::printf(" guards_before=%d guards_after=%d\n", int(guards(s0)), int(guards(s1)));
  }
  std::printf("done\n");
  return 0;
}
