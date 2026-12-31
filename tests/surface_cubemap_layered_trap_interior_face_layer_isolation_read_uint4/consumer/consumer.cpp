#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "api.h"
#include "cuda_builtins.h"
#include <cuda_runtime.h>

namespace {

constexpr int kWidth = 2;
constexpr int kHeight = 2;
constexpr int kLayers = 12;
constexpr int kCells = kWidth * kHeight * kLayers;  // 48 uint4 elements = 768 bytes
constexpr int kStep = int(sizeof(uint4));           // 16 bytes
constexpr int kValidXBytes = kStep;
constexpr int kValidY = 0;
constexpr int kGuardBytes = 96;
constexpr uint8_t kPrefixByte = 0x3Au;
constexpr uint8_t kSuffixByte = 0xA3u;

static_assert(sizeof(uint4) == 16);

static inline uint4 seed_word(int x, int y, int layer) {
  const uint32_t base = 0xC1000000u | (uint32_t(layer) << 16) | (uint32_t(y) << 12) | (uint32_t(x) << 8);
  return uint4{base | 0u, base | 1u, base | 2u, base | 3u};
}

static inline bool eq_uint4(uint4 a, uint4 b) {
  return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

struct GuardedSurfaceCubemapLayeredUint4 {
  alignas(16) std::array<uint8_t, kGuardBytes> prefix{};
  alignas(16) std::array<uint4, kCells> payload{};
  std::array<uint8_t, kGuardBytes> suffix{};  // Without a gap after the payload

  GuardedSurfaceCubemapLayeredUint4() {
    prefix.fill(kPrefixByte);
    for (int face = 0; face < kLayers; ++face)
      for (int y = 0; y < kHeight; ++y)
        for (int x = 0; x < kWidth; ++x)
          payload[(face * kHeight + y) * kWidth + x] = seed_word(x, y, face);
    suffix.fill(kSuffixByte);
  }

  bool guards_intact() const {
    for (uint8_t b : prefix) if (b != kPrefixByte) return false;
    for (uint8_t b : suffix) if (b != kSuffixByte) return false;
    return true;
  }
};

static_assert(offsetof(GuardedSurfaceCubemapLayeredUint4, payload) ==
              offsetof(GuardedSurfaceCubemapLayeredUint4, prefix) + kGuardBytes);
static_assert(offsetof(GuardedSurfaceCubemapLayeredUint4, suffix) ==
              offsetof(GuardedSurfaceCubemapLayeredUint4, payload) + kCells * kStep);

static void print_payload(const std::array<uint4, kCells>& arr) {
  std::printf("payload=");
  for (int i = 0; i < kCells; ++i) {
    std::printf("%s%08x,%08x,%08x,%08x", i ? "," : "", arr[i].x, arr[i].y, arr[i].z, arr[i].w);
  }
}

static int run_case(const char* mode_case) {
  GuardedSurfaceCubemapLayeredUint4 buf;
  emu::Surface binding(cudaSurfaceTypeCubemapLayered, buf.payload.data(),
                       buf.payload.size() * sizeof(uint4), kStep, kWidth, kHeight, kLayers);
  cudaSurfaceObject_t surf = binding.object();

  const bool bad_prefix = std::strcmp(mode_case, "corrupt_prefix_guard") == 0;
  const bool bad_suffix = std::strcmp(mode_case, "corrupt_suffix_guard") == 0;
  const bool cube_one = std::strcmp(mode_case, "cube_one") == 0;
  if (!bad_prefix && !bad_suffix && !cube_one && std::strcmp(mode_case, "cube_zero") != 0) {
    std::fprintf(stderr, "unknown case: %s\n", mode_case);
    return 2;
  }
  const int face = cube_one || bad_prefix || bad_suffix ? 7 : 1;
  uint4 value{0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu};
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    surfCubemapLayeredread(&value, surf, kValidXBytes, kValidY, face, cudaBoundaryModeTrap);
  });

  if (bad_prefix) buf.prefix.back() ^= 0x01u;
  if (bad_suffix) buf.suffix[0] ^= 0x01u;

  if (!buf.guards_intact()) {
    std::fprintf(stderr, "guard byte corruption detected\n");
    return 4;
  }

  for (int layer = 0; layer < kLayers; ++layer) {
    for (int y = 0; y < kHeight; ++y) {
      for (int x = 0; x < kWidth; ++x) {
        const int idx = (layer * kHeight + y) * kWidth + x;
        if (!eq_uint4(buf.payload[idx], seed_word(x, y, layer))) {
          std::fprintf(stderr, "unexpected uint4 at (%d,%d,%d)\n", x, y, layer);
          return 3;
        }
      }
    }
  }

  std::printf("case=%s dims=%dx%dx%d elem_bytes=%d x_bytes=%d y=%d queried_layerface=%d guards_intact=1 ",
              mode_case, kWidth, kHeight, kLayers, kStep, kValidXBytes, kValidY, face);
  std::printf("value=%08x,%08x,%08x,%08x ", value.x, value.y, value.z, value.w);
  print_payload(buf.payload);
  std::printf("\n");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  alignas(128) static thread_local unsigned char guard[4096];
  emu::shared_region(guard, sizeof guard);

  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <case>\n", argv[0]);
    return 2;
  }
  return run_case(argv[1]);
}
