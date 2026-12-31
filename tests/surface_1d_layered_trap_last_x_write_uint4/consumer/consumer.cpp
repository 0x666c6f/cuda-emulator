#include <array>
#include <cstddef>
#include <cstdio>
#include <cstring>

#include "api.h"
#include "cuda_builtins.h"
#include <cuda_runtime.h>

namespace {
constexpr int width = 3;
constexpr int layers = 3;
constexpr int guard_size = 48;
static_assert(sizeof(uint4) == 16);

struct Storage {
  alignas(uint4) std::array<unsigned char, guard_size> prefix;
  alignas(uint4) std::array<uint4, width * layers> backing;
  std::array<unsigned char, guard_size> suffix;
};
static_assert(offsetof(Storage, backing) == guard_size);
static_assert(offsetof(Storage, suffix) == guard_size + 144);

bool dump(const void* data, std::size_t bytes) {
  return std::fwrite(data, 1, bytes, stdout) == bytes;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3 || (std::strcmp(argv[1], "1") && std::strcmp(argv[1], "2"))) return 2;
  const bool prefix_fault = std::strcmp(argv[2], "prefix") == 0;
  const bool suffix_fault = std::strcmp(argv[2], "suffix") == 0;
  if (!prefix_fault && !suffix_fault && std::strcmp(argv[2], "clean")) return 2;

  Storage storage{};
  storage.prefix.fill(0x3a);
  storage.suffix.fill(0xa3);
  if (std::fread(storage.backing.data(), 1, sizeof storage.backing, stdin) != sizeof storage.backing)
    return 3;

  emu::require_build();
  alignas(128) static thread_local unsigned char shared[4096];
  emu::shared_region(shared, sizeof shared);
  emu::Surface surface(cudaSurfaceType1DLayered, storage.backing.data(), sizeof storage.backing,
                       sizeof(uint4), width, 1, layers);
  const uint4 value{0x11a2b3c4u, 0x22d5e6f7u, 0x3308192au, 0x443b4c5du};
  const int layer = argv[1][0] - '0';
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x == 0)
      surf1DLayeredwrite(value, surface.object(), 32, layer, cudaBoundaryModeTrap);
  });
  if (prefix_fault) storage.prefix.back() ^= 1;
  if (suffix_fault) storage.suffix.front() ^= 1;

  return !(dump(storage.backing.data(), sizeof storage.backing) &&
           dump(storage.prefix.data(), storage.prefix.size()) &&
           dump(storage.suffix.data(), storage.suffix.size()));
}
