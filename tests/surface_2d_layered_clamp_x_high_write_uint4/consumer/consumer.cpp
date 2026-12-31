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
constexpr int kHighX1Bytes = kWidth * kStep;
constexpr int kHighX2Bytes = (kWidth + 1) * kStep;
constexpr int kValidY = 0;
constexpr int kValidLayer = 1;
constexpr int kRowStart = (kValidLayer * kHeight + kValidY) * kWidth;
constexpr int kLastCol = kWidth - 1;
constexpr int kTarget = kRowStart + kLastCol;
constexpr int kSpill1 = kRowStart + kHighX1Bytes / kStep;
constexpr int kSpill2 = kRowStart + kHighX2Bytes / kStep;
constexpr int kGuardBytes = 64;
constexpr uint8_t kPrefixByte = 0x3Au;
constexpr uint8_t kSuffixByte = 0xA3u;

static_assert(sizeof(uint4) == 16);
static_assert(kValidY + 1 < kHeight && kValidLayer + 1 < kLayers);
static_assert(kSpill1 == kTarget + 1 && kSpill2 == kTarget + 2 && kSpill2 < kCells);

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

  int queried_x_bytes = kHighX1Bytes;
  uint4 expect_target = seed_word(kLastCol, kValidY, kValidLayer);

  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    if (std::strcmp(mode_case, "clamp_high_x1") == 0 ||
        std::strcmp(mode_case, "corrupt_prefix_guard") == 0 ||
        std::strcmp(mode_case, "corrupt_suffix_guard") == 0 ||
        std::strcmp(mode_case, "corrupt_spill1") == 0 ||
        std::strcmp(mode_case, "corrupt_spill2") == 0) {
      queried_x_bytes = kHighX1Bytes;
      expect_target = v1;
      surf2DLayeredwrite(v1, surf, kHighX1Bytes, kValidY, kValidLayer, cudaBoundaryModeClamp);
    } else if (std::strcmp(mode_case, "clamp_high_x2") == 0) {
      queried_x_bytes = kHighX2Bytes;
      expect_target = v2;
      surf2DLayeredwrite(v2, surf, kHighX2Bytes, kValidY, kValidLayer, cudaBoundaryModeClamp);
    } else if (std::strcmp(mode_case, "zero_high_x1") == 0) {
      queried_x_bytes = kHighX1Bytes;
      expect_target = seed_word(kLastCol, kValidY, kValidLayer);
      surf2DLayeredwrite(v1, surf, kHighX1Bytes, kValidY, kValidLayer, cudaBoundaryModeZero);
    } else if (std::strcmp(mode_case, "zero_high_x2") == 0) {
      queried_x_bytes = kHighX2Bytes;
      surf2DLayeredwrite(v2, surf, queried_x_bytes, kValidY, kValidLayer, cudaBoundaryModeZero);
    } else {
      std::fprintf(stderr, "unknown case: %s\n", mode_case);
      std::exit(2);
    }
  });

  if (std::strcmp(mode_case, "corrupt_prefix_guard") == 0) {
    buf.prefix[kGuardBytes - kStep] ^= 0x01u;
  } else if (std::strcmp(mode_case, "corrupt_suffix_guard") == 0) {
    buf.suffix[0] ^= 0x01u;
  } else if (std::strcmp(mode_case, "corrupt_spill1") == 0) {
    buf.payload[kSpill1] = v1;
  } else if (std::strcmp(mode_case, "corrupt_spill2") == 0) {
    buf.payload[kSpill2] = v2;
  }

  if (!buf.guards_intact()) {
    std::fprintf(stderr, "guard byte corruption detected\n");
    return 4;
  }

  for (int layer = 0; layer < kLayers; ++layer) {
    for (int y = 0; y < kHeight; ++y) {
      for (int x = 0; x < kWidth; ++x) {
        const int idx = (layer * kHeight + y) * kWidth + x;
        const bool is_target = (idx == kTarget);
        const uint4 want = is_target ? expect_target : seed_word(x, y, layer);
        if (!eq_uint4(buf.payload[idx], want)) {
          std::fprintf(stderr, "unexpected uint4 at (%d,%d,%d)\n", x, y, layer);
          return 3;
        }
      }
    }
  }

  const uint4& t = buf.payload[kTarget];
  std::printf("case=%s dims=%dx%dx%d elem_bytes=%d queried_x_bytes=%d y=%d layer=%d "
              "target_word=%08x,%08x,%08x,%08x guards_intact=1 ",
              mode_case, kWidth, kHeight, kLayers, kStep, queried_x_bytes, kValidY, kValidLayer,
              t.x, t.y, t.z, t.w);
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
