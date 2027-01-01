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

constexpr int kWidth = 3;
constexpr int kHeight = 2;
constexpr int kLayers = 3;
constexpr int kCells = kWidth * kHeight * kLayers;  // 18 uint4 elements = 288 bytes
constexpr int kStep = int(sizeof(uint4));           // 16 bytes
constexpr int kValidXBytes = kStep;
constexpr int kValidY = 1;
constexpr int kValidLayer = kLayers - 1;
constexpr int kHighLayer = kLayers;
constexpr int kWrongLayer = kValidLayer - 1;
constexpr int kValidCol = kValidXBytes / kStep;
constexpr int kValidCell = (kValidLayer * kHeight + kValidY) * kWidth + kValidCol;
constexpr int kWrongCell = (kWrongLayer * kHeight + kValidY) * kWidth + kValidCol;
constexpr int kUncheckedOffset = ((kHighLayer * kHeight + kValidY) * kWidth + kValidCol) * kStep;
constexpr int kSuffixHit = kUncheckedOffset - kCells * kStep;
constexpr int kGuardBytes = 96;
constexpr uint8_t kPrefixByte = 0x3Au;
constexpr uint8_t kSuffixByte = 0xA3u;

static_assert(sizeof(uint4) == 16);
static_assert(kSuffixHit >= 0 && kSuffixHit + kStep <= kGuardBytes);

static inline uint4 seed_word(int x, int y, int layer) {
  const uint32_t base = 0xC1000000u | (uint32_t(layer) << 16) | (uint32_t(y) << 12) | (uint32_t(x) << 8);
  return uint4{base | 0u, base | 1u, base | 2u, base | 3u};
}

static inline bool eq_uint4(uint4 a, uint4 b) {
  return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

struct GuardedSurface2DLayeredUint4 {
  alignas(16) std::array<uint8_t, kGuardBytes> prefix{};
  alignas(16) std::array<uint4, kCells> payload{};
  std::array<uint8_t, kGuardBytes> suffix{};  // Without a gap after the payload

  GuardedSurface2DLayeredUint4() {
    prefix.fill(kPrefixByte);
    for (auto& v : payload) v = uint4{0u, 0u, 0u, 0u};
    suffix.fill(kSuffixByte);
  }

  bool guards_intact() const {
    for (uint8_t b : prefix) if (b != kPrefixByte) return false;
    for (uint8_t b : suffix) if (b != kSuffixByte) return false;
    return true;
  }
};

static_assert(offsetof(GuardedSurface2DLayeredUint4, payload) ==
              offsetof(GuardedSurface2DLayeredUint4, prefix) + kGuardBytes);
static_assert(offsetof(GuardedSurface2DLayeredUint4, suffix) ==
              offsetof(GuardedSurface2DLayeredUint4, payload) + kCells * kStep);

static void print_payload(const std::array<uint4, kCells>& arr) {
  std::printf("payload=");
  for (int i = 0; i < kCells; ++i) {
    std::printf("%s%08x,%08x,%08x,%08x", i ? "," : "", arr[i].x, arr[i].y, arr[i].z, arr[i].w);
  }
}

static int run_case(const char* mode_case) {
  const uint4 v1 = uint4{0x11A2B3C4u, 0x22D5E6F7u, 0x3308192Au, 0x443B4C5Du};
  const uint4 v2 = uint4{0x556E7F80u, 0x6691A2B3u, 0x77C4D5E6u, 0x88F70819u};

  GuardedSurface2DLayeredUint4 buf;
  emu::Surface binding(cudaSurfaceType2DLayered, buf.payload.data(),
                       buf.payload.size() * sizeof(uint4), kStep, kWidth, kHeight, kLayers);
  cudaSurfaceObject_t surf = binding.object();

  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    for (int layer = 0; layer < kLayers; ++layer) {
      for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
          surf2DLayeredwrite(seed_word(x, y, layer), surf, x * kStep, y, layer, cudaBoundaryModeTrap);
        }
      }
    }
  });

  const bool zero = std::strcmp(mode_case, "zero_high_layer") == 0;
  const bool wrong = std::strcmp(mode_case, "wrong_valid_layer") == 0;
  const bool bad_prefix = std::strcmp(mode_case, "corrupt_prefix_guard") == 0;
  const bool bad_suffix = std::strcmp(mode_case, "corrupt_suffix_guard") == 0;
  if (!zero && !wrong && !bad_prefix && !bad_suffix && std::strcmp(mode_case, "valid_layer") != 0) {
    std::fprintf(stderr, "unknown case: %s\n", mode_case);
    return 2;
  }
  const int queried_layer = wrong ? kWrongLayer : (zero ? kHighLayer : kValidLayer);
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    surf2DLayeredwrite(v1, surf, kValidXBytes, kValidY, kValidLayer, cudaBoundaryModeZero);
    if (zero || wrong) {
      surf2DLayeredwrite(v2, surf, kValidXBytes, kValidY, queried_layer, cudaBoundaryModeZero);
    }
  });

  if (bad_prefix) buf.prefix[kGuardBytes - 1] ^= 0x01u;
  if (bad_suffix) buf.suffix[kSuffixHit] ^= 0x01u;

  if (!buf.guards_intact()) {
    std::fprintf(stderr, "guard byte corruption detected\n");
    return 4;
  }

  for (int layer = 0; layer < kLayers; ++layer) {
    for (int y = 0; y < kHeight; ++y) {
      for (int x = 0; x < kWidth; ++x) {
        const int idx = (layer * kHeight + y) * kWidth + x;
        uint4 want = seed_word(x, y, layer);
        if (idx == kValidCell) want = v1;
        if (wrong && idx == kWrongCell) want = v2;
        if (!eq_uint4(buf.payload[idx], want)) {
          std::fprintf(stderr, "unexpected uint4 at (%d,%d,%d)\n", x, y, layer);
          return 3;
        }
      }
    }
  }

  std::printf("case=%s dims=%dx%dx%d elem_bytes=%d x_bytes=%d y=%d queried_layer=%d guards_intact=1 ",
              mode_case, kWidth, kHeight, kLayers, kStep, kValidXBytes, kValidY, queried_layer);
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
