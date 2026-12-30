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
constexpr int kLastLegalY = kHeight - 1;            // 1
constexpr int kHighOobY = kHeight;                  // 2 (one-past-height Y)
constexpr int kValidLayer = 2;                      // 0 <= 2 < 3
constexpr uint32_t kWriteVal = 0x5A3C7E19u;
constexpr int kGuardBytes = 64;  // OOB write at (x=1, y=2, layer=2) would land at byte 76 (suffix byte 4)
static_assert(((kValidLayer * kHeight + kHighOobY) * kWidth + kValidCol + 1) * kStep <= kCells * kStep + kGuardBytes);
constexpr uint8_t kPrefixByte = 0x7Du;
constexpr uint8_t kSuffixByte = 0xD7u;

static constexpr uint32_t seed_word(int x, int y, int layer) {
  return 0x91000000u | (uint32_t(layer) << 16) | (uint32_t(y) << 8) | uint32_t(x);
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
    if (std::strcmp(mode_case, "baseline") == 0 ||
        std::strcmp(mode_case, "corrupt_suffix_guard") == 0) {
      surf2DLayeredwrite(kWriteVal, surf, kValidXBytes, kLastLegalY, kValidLayer, cudaBoundaryModeTrap);
    } else if (std::strcmp(mode_case, "trap_write") == 0) {
      surf2DLayeredwrite(kWriteVal, surf, kValidXBytes, kHighOobY, kValidLayer, cudaBoundaryModeTrap);
    } else if (std::strcmp(mode_case, "clamp_write_control") == 0) {
      surf2DLayeredwrite(kWriteVal, surf, kValidXBytes, kHighOobY, kValidLayer, cudaBoundaryModeClamp);
    } else if (std::strcmp(mode_case, "zero_write_control") == 0) {
      surf2DLayeredwrite(kWriteVal, surf, kValidXBytes, kHighOobY, kValidLayer, cudaBoundaryModeZero);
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

  const bool expect_updated =
      std::strcmp(mode_case, "baseline") == 0 || std::strcmp(mode_case, "clamp_write_control") == 0;
  for (int layer = 0; layer < kLayers; ++layer) {
    for (int y = 0; y < kHeight; ++y) {
      for (int x = 0; x < kWidth; ++x) {
        const int idx = (layer * kHeight + y) * kWidth + x;
        const bool is_target = (x == kValidCol && y == kLastLegalY && layer == kValidLayer);
        const uint32_t want = (expect_updated && is_target) ? kWriteVal : seed_word(x, y, layer);
        if (buf.payload[idx] != want) {
          std::fprintf(stderr, "unexpected word at (%d,%d,%d): got %08x want %08x\n",
                       x, y, layer, buf.payload[idx], want);
          return 3;
        }
      }
    }
  }

  const int queried_y = (std::strcmp(mode_case, "baseline") == 0) ? kLastLegalY : kHighOobY;
  const int target_idx = (kValidLayer * kHeight + kLastLegalY) * kWidth + kValidCol;
  std::printf("case=%s dims=%dx%dx%d x_bytes=%d last_legal_y=%d queried_y=%d layer=%d "
              "target_word=%08x guards_intact=1 ",
              mode_case, kWidth, kHeight, kLayers, kValidXBytes, kLastLegalY,
              queried_y, kValidLayer, buf.payload[target_idx]);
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
