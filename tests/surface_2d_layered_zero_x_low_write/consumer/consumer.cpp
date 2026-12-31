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
constexpr int kCells = kWidth * kHeight * kLayers;  // 18 words = 72 bytes
constexpr int kStep = int(sizeof(uint32_t));
constexpr int kFirstLegalCol = 0;
constexpr int kFirstXBytes = 0;                     // 0 bytes (first legal column)
constexpr int kNegX1Bytes = -1 * kStep;             // -4 bytes (first negative aligned X)
constexpr int kNegX2Bytes = -2 * kStep;             // -8 bytes (one offset farther)
constexpr int kValidY = 1;
constexpr int kValidLayer = 1;                      // middle layer (layers 0 & 2 untouched)
constexpr uint32_t kValidWriteVal = 0x6C73D45Fu;
constexpr uint32_t kOobWriteVal = 0xB7A69584u;
constexpr int kGuardBytes = 64;
constexpr uint8_t kPrefixByte = 0x5Bu;
constexpr uint8_t kSuffixByte = 0xB5u;

// Raw linear byte offsets for x = -1 and x = -2 at (y = 1, layer = 1) are bytes 32 and 28,
// both strictly inside the checked 72 B payload.
static_assert(((kValidLayer * kHeight + kValidY) * kWidth - 2) * kStep >= 0);
static_assert(((kValidLayer * kHeight + kValidY) * kWidth - 1) * kStep + kStep <= kCells * kStep);

static constexpr uint32_t seed_word(int x, int y, int layer) {
  return 0xF1000000u | (uint32_t(layer) << 16) | (uint32_t(y) << 8) | uint32_t(x);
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

static_assert(offsetof(GuardedSurface2DLayered, payload) ==
              offsetof(GuardedSurface2DLayered, prefix) + kGuardBytes);
static_assert(offsetof(GuardedSurface2DLayered, suffix) ==
              offsetof(GuardedSurface2DLayered, payload) + kCells * kStep);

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
      surf2DLayeredwrite(kValidWriteVal, surf, kFirstXBytes, kValidY, kValidLayer, cudaBoundaryModeZero);
    } else if (std::strcmp(mode_case, "zero_neg_x_write") == 0) {
      surf2DLayeredwrite(kValidWriteVal, surf, kFirstXBytes, kValidY, kValidLayer, cudaBoundaryModeZero);
      surf2DLayeredwrite(kOobWriteVal, surf, kNegX1Bytes, kValidY, kValidLayer, cudaBoundaryModeZero);
      surf2DLayeredwrite(kOobWriteVal, surf, kNegX2Bytes, kValidY, kValidLayer, cudaBoundaryModeZero);
    } else if (std::strcmp(mode_case, "clamp_substitution") == 0) {
      surf2DLayeredwrite(kValidWriteVal, surf, kFirstXBytes, kValidY, kValidLayer, cudaBoundaryModeZero);
      surf2DLayeredwrite(kOobWriteVal, surf, kNegX1Bytes, kValidY, kValidLayer, cudaBoundaryModeClamp);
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
        const bool is_target = (x == kFirstLegalCol && y == kValidY && layer == kValidLayer);
        const uint32_t want = is_target ? expect_target : seed_word(x, y, layer);
        if (buf.payload[idx] != want) {
          std::fprintf(stderr, "unexpected word at (%d,%d,%d): got %08x want %08x\n",
                       x, y, layer, buf.payload[idx], want);
          return 3;
        }
      }
    }
  }

  const int target_idx = (kValidLayer * kHeight + kValidY) * kWidth + kFirstLegalCol;
  std::printf("case=%s dims=%dx%dx%d first_x_bytes=%d neg1_x_bytes=%d neg2_x_bytes=%d y=%d layer=%d "
              "target_word=%08x guards_intact=1 ",
              mode_case, kWidth, kHeight, kLayers, kFirstXBytes, kNegX1Bytes, kNegX2Bytes,
              kValidY, kValidLayer, buf.payload[target_idx]);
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
