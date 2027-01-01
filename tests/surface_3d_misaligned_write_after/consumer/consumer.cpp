// The ten accesses of probe.cu (GB10 jobs 3627 and 3629) on a 3x2x3 uint32_t 3D surface whose texels and 16-byte guards
// are in a file mapped MAP_SHARED, so check.py reads every byte after the process has ended, as the GB10 probe's parent did.
//   consumer FILE CASE   (CASE 0-9 in the order of probe.cu's kCases)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "api.h"
#include "cuda_builtins.h"

namespace {
constexpr int kWidth = 3, kHeight = 2, kDepth = 3, kGuard = 16, kData = kWidth * kHeight * kDepth * 4;
constexpr int kAlignedXBytes = 4, kMisalignedXBytes = 5, kValidY = 1, kValidZ = 1;
constexpr uint32_t kWriteValue = 0xC0DE0321u;
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const int c = std::atoi(argv[2]);
  if (c < 0 || c > 9) return 2;
  const int fd = open(argv[1], O_RDWR);
  struct stat info {};
  if (fd < 0 || fstat(fd, &info) || info.st_size != kData + 2 * kGuard) return 3;
  auto* bytes = static_cast<unsigned char*>(mmap(nullptr, kData + 2 * kGuard, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
  close(fd);
  if (bytes == MAP_FAILED) return 3;
  emu::require_build();
  alignas(128) static thread_local unsigned char guard[4096];
  emu::shared_region(guard, sizeof guard);
  emu::Surface binding(cudaSurfaceType3D, bytes + kGuard, kData, 4, kWidth, kHeight, kDepth);
  const cudaSurfaceObject_t s = binding.object();
  uint32_t out = 0xCAFEBABEu;
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    uint32_t v = 0xCAFEBABEu;
    switch (c) {
      case 0: surf3Dwrite(kWriteValue, s, kMisalignedXBytes, kValidY, kValidZ, cudaBoundaryModeTrap); break;
      case 1: surf3Dwrite(kWriteValue, s, kMisalignedXBytes, kValidY, kValidZ); break;
      case 2: surf3Dread(&v, s, kMisalignedXBytes, kValidY, kValidZ, cudaBoundaryModeTrap); out = v; break;
      case 3: surf3Dread(&v, s, kMisalignedXBytes, kValidY, kValidZ); out = v; break;
      case 4: out = surf3Dread<uint32_t>(s, kMisalignedXBytes, kValidY, kValidZ, cudaBoundaryModeTrap); break;
      case 5: out = surf3Dread<uint32_t>(s, kMisalignedXBytes, kValidY, kValidZ); break;
      case 6: surf3Dwrite(kWriteValue, s, kMisalignedXBytes, kValidY, kValidZ, cudaBoundaryModeClamp); break;
      case 7: surf3Dread(&v, s, kMisalignedXBytes, kValidY, kValidZ, cudaBoundaryModeZero); out = v; break;
      case 8: surf3Dwrite(kWriteValue, s, kAlignedXBytes, kValidY, kValidZ, cudaBoundaryModeTrap); break;
      case 9: out = surf3Dread<uint32_t>(s, kAlignedXBytes, kValidY, kValidZ, cudaBoundaryModeTrap); break;
    }
  });
  std::printf("out=%08x\n", out);
  return munmap(bytes, kData + 2 * kGuard) ? 3 : 0;
}
