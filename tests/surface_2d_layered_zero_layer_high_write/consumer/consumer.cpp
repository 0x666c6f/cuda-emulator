#include <array>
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
constexpr int kCells = kWidth * kHeight * kLayers;  // 18 words = 72 bytes
constexpr int kStep = int(sizeof(uint32_t));
constexpr int kValidX = 1;
constexpr int kValidXBytes = kValidX * kStep;       // 4 bytes
constexpr int kValidY = 0;
constexpr int kLastLayer = kLayers - 1;             // 2 (final valid layer)
constexpr int kHighLayer1 = kLayers;                // 3 (first out-of-range layer)
constexpr int kHighLayer2 = kLayers + 1;            // 4 (one layer farther)
constexpr uint32_t kValidWriteVal = 0x5B92C34Eu;
constexpr uint32_t kOobWriteVal = 0xC6B5A493u;
constexpr int kGuardBytes = 64;  // The two rejected writes would be at bytes 76 and 100 of the payload, that is 4 and 28 of the suffix
static_assert(((kHighLayer2 * kHeight + kValidY) * kWidth + kValidX + 1) * kStep <= kCells * kStep + kGuardBytes);
constexpr uint8_t kPrefixByte = 0x6Eu;
constexpr uint8_t kSuffixByte = 0xE6u;

static constexpr uint32_t seed_word(int x, int y, int layer) {
  return 0xE8000000u | (uint32_t(layer) << 16) | (uint32_t(y) << 8) | uint32_t(x);
}

struct GuardedSurface2DLayered {
  alignas(16) std::array<uint8_t, kGuardBytes> prefix{};
  alignas(16) std::array<uint32_t, kCells> payload{};
  std::array<uint8_t, kGuardBytes> suffix{};  // Without a gap after the payload

  GuardedSurface2DLayered() {
    prefix.fill(kPrefixByte);
    payload.fill(0u);
    suffix.fill(kSuffixByte);
  }

  bool guards_intact() const {
    for (uint8_t b : prefix) if (b != kPrefixByte) return false;
    for (uint8_t b : suffix) if (b != kSuffixByte) return false;
    return true;
  }
};

static void print_words(const char* label, const std::array<uint32_t, kCells>& arr) {
  std::printf("%s=", label);
  for (int i = 0; i < kCells; ++i) {
    std::printf("%s%08x", i ? "," : "", arr[i]);
  }
}

static int run_case(const char* mode_case) {
  GuardedSurface2DLayered buf;
  emu::Surface binding(cudaSurfaceType2DLayered, buf.payload.data(),
                       buf.payload.size() * sizeof(uint32_t), kStep, kWidth, kHeight, kLayers);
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

  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    if (std::strcmp(mode_case, "valid_write") == 0 ||
        std::strcmp(mode_case, "corrupt_suffix_guard") == 0) {
      surf2DLayeredwrite(kValidWriteVal, surf, kValidXBytes, kValidY, kLastLayer, cudaBoundaryModeZero);
    } else if (std::strcmp(mode_case, "zero_high_layer_write") == 0) {
      surf2DLayeredwrite(kValidWriteVal, surf, kValidXBytes, kValidY, kLastLayer, cudaBoundaryModeZero);
      surf2DLayeredwrite(kOobWriteVal, surf, kValidXBytes, kValidY, kHighLayer1, cudaBoundaryModeZero);
      surf2DLayeredwrite(kOobWriteVal, surf, kValidXBytes, kValidY, kHighLayer2, cudaBoundaryModeZero);
    } else if (std::strcmp(mode_case, "clamp_substitution") == 0) {
      surf2DLayeredwrite(kValidWriteVal, surf, kValidXBytes, kValidY, kLastLayer, cudaBoundaryModeZero);
      surf2DLayeredwrite(kOobWriteVal, surf, kValidXBytes, kValidY, kHighLayer1, cudaBoundaryModeClamp);
    } else {
      std::fprintf(stderr, "unknown case: %s\n", mode_case);
      std::exit(2);
    }
  });

  if (std::strcmp(mode_case, "corrupt_suffix_guard") == 0) {
    buf.suffix[0] ^= 0x01u;
  }

  if (!buf.guards_intact()) {
    std::fprintf(stderr, "guard byte corruption detected\n");
    return 4;
  }

  const uint32_t expect_target =
      (std::strcmp(mode_case, "clamp_substitution") == 0) ? kOobWriteVal : kValidWriteVal;
  for (int layer = 0; layer < kLayers; ++layer) {
    for (int y = 0; y < kHeight; ++y) {
      for (int x = 0; x < kWidth; ++x) {
        const int idx = (layer * kHeight + y) * kWidth + x;
        const bool is_target = (x == kValidX && y == kValidY && layer == kLastLayer);
        const uint32_t want = is_target ? expect_target : seed_word(x, y, layer);
        if (buf.payload[idx] != want) {
          std::fprintf(stderr, "unexpected word at (%d,%d,%d): got %08x want %08x\n",
                       x, y, layer, buf.payload[idx], want);
          return 3;
        }
      }
    }
  }

  const int target_idx = (kLastLayer * kHeight + kValidY) * kWidth + kValidX;
  std::printf("case=%s dims=%dx%dx%d x_bytes=%d y=%d last_layer=%d high1_layer=%d high2_layer=%d "
              "target_word=%08x guards_intact=1 ",
              mode_case, kWidth, kHeight, kLayers, kValidXBytes, kValidY,
              kLastLayer, kHighLayer1, kHighLayer2, buf.payload[target_idx]);
  print_words("payload", buf.payload);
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
