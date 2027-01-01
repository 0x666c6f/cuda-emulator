#include <cstdlib>
#include <cstring>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "api.h"
#include "cuda_builtins.h"
#include <cuda_runtime.h>

int main(int argc, char** argv) {
  constexpr int guard_bytes = 96;
  constexpr int backing_bytes = 768;
  constexpr int total_bytes = backing_bytes + 2 * guard_bytes;
  if (argc != 6) return 2;
  const bool prefix_fault = std::strcmp(argv[5], "prefix") == 0;
  const bool suffix_fault = std::strcmp(argv[5], "suffix") == 0;
  if (!prefix_fault && !suffix_fault && std::strcmp(argv[5], "clean") != 0) return 2;

  const int fd = open(argv[1], O_RDWR);
  if (fd < 0) return 3;
  struct stat info {};
  if (fstat(fd, &info) != 0 || info.st_size != total_bytes) {
    close(fd);
    return 3;
  }
  void* mapping = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  if (mapping == MAP_FAILED) return 3;
  auto* bytes = static_cast<unsigned char*>(mapping);

  emu::require_build();
  alignas(128) static thread_local unsigned char shared[4096];
  emu::shared_region(shared, sizeof shared);
  {
    emu::Surface surface(cudaSurfaceTypeCubemapLayered, bytes + guard_bytes, backing_bytes,
                         sizeof(uint4), 2, 2, 12);
    const int x = std::atoi(argv[2]);
    const int y = std::atoi(argv[3]);
    const int face = std::atoi(argv[4]);
    const uint4 value{0x11a2b3c4u, 0x22d5e6f7u, 0x33b8192au, 0x443b4c5du};
    emu::run_grid(1, 32, 0, [&] {
      if (threadIdx.x == 0)
        surfCubemapLayeredwrite(value, surface.object(), x, y, face, cudaBoundaryModeTrap);
    });
  }
  if (prefix_fault) bytes[guard_bytes - 1] ^= 1;
  if (suffix_fault) bytes[guard_bytes + backing_bytes] ^= 1;
  return munmap(mapping, total_bytes) == 0 ? 0 : 3;
}
