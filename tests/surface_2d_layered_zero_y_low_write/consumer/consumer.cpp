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
constexpr int kValidCol = 1;                        // 0 <= 1 < 3
constexpr int kValidXBytes = kValidCol * kStep;     // 4 bytes
constexpr int kValidY = 0;                          // first legal row
constexpr int kNegY1 = -1;                          // first negative row
constexpr int kNegY2 = -2;                          // second negative row
constexpr int kValidLayer = 1;                      // middle layer (neighbors 0 and 2 untouched)
constexpr uint32_t kValidWriteVal = 0x9A41E307u;
constexpr uint32_t kOobWriteVal = 0xF1E2D3C4u;
constexpr int kGuardBytes = 16;
constexpr uint8_t kPrefixByte = 0x2Du;
constexpr uint8_t kSuffixByte = 0xD2u;

static constexpr uint32_t seed_word(int x, int y, int layer) {
  return 0x8B000000u | (uint32_t(layer) << 16) | (uint32_t(y) << 8) | uint32_t(x);
}

struct GuardedSurface2DLayered {
  alignas(16) std::array<uint8_t, kGuardBytes> prefix{};
  alignas(16) std::array<uint32_t, kCells> payload{};
  alignas(16) std::array<uint8_t, kGuardBytes> suffix{};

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
        std::strcmp(mode_case, "corrupt_prefix_guard") == 0) {
      surf2DLayeredwrite(kValidWriteVal, surf, kValidXBytes, kValidY, kValidLayer, cudaBoundaryModeZero);
    } else if (std::strcmp(mode_case, "zero_neg_y_write") == 0) {
      surf2DLayeredwrite(kValidWriteVal, surf, kValidXBytes, kValidY, kValidLayer, cudaBoundaryModeZero);
      surf2DLayeredwrite(kOobWriteVal, surf, kValidXBytes, kNegY1, kValidLayer, cudaBoundaryModeZero);
      surf2DLayeredwrite(kOobWriteVal, surf, kValidXBytes, kNegY2, kValidLayer, cudaBoundaryModeZero);
    } else if (std::strcmp(mode_case, "clamp_substitution") == 0) {
      surf2DLayeredwrite(kValidWriteVal, surf, kValidXBytes, kValidY, kValidLayer, cudaBoundaryModeZero);
      surf2DLayeredwrite(kOobWriteVal, surf, kValidXBytes, kNegY1, kValidLayer, cudaBoundaryModeClamp);
    } else {
      std::fprintf(stderr, "unknown case: %s\n", mode_case);
      std::exit(2);
    }
  });

  if (std::strcmp(mode_case, "corrupt_prefix_guard") == 0) {
    buf.prefix[0] ^= 0x01u;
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
        const bool is_target = (x == kValidCol && y == kValidY && layer == kValidLayer);
        const uint32_t want = is_target ? expect_target : seed_word(x, y, layer);
        if (buf.payload[idx] != want) {
          std::fprintf(stderr, "unexpected word at (%d,%d,%d): got %08x want %08x\n",
                       x, y, layer, buf.payload[idx], want);
          return 3;
        }
      }
    }
  }

  const int target_idx = (kValidLayer * kHeight + kValidY) * kWidth + kValidCol;
  std::printf("case=%s dims=%dx%dx%d x_bytes=%d valid_y=%d neg1_y=%d neg2_y=%d layer=%d "
              "target_word=%08x guards_intact=1 ",
              mode_case, kWidth, kHeight, kLayers, kValidXBytes, kValidY, kNegY1, kNegY2,
              kValidLayer, buf.payload[target_idx]);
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
