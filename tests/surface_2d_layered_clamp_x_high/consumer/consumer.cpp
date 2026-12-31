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
constexpr int kCells = kWidth * kHeight * kLayers;      // 18 words = 72 bytes
constexpr int kStep = int(sizeof(uint32_t));
constexpr int kLastLegalXBytes = (kWidth - 1) * kStep;  // 8 bytes (col 2)
constexpr int kHighOobXBytes = kWidth * kStep;          // 12 bytes (aligned one-past-width)
constexpr int kValidY = 1;                              // 0 <= 1 < 2
constexpr int kValidLayer = 1;                          // 0 <= 1 < 3
constexpr int kWrongLayer = 2;                          // distinct valid layer
constexpr int kGuardBytes = 16;
constexpr uint8_t kPrefixByte = 0xF3u;
constexpr uint8_t kSuffixByte = 0x3Fu;

static constexpr uint32_t seed_word(int x, int y, int layer) {
  return 0xC4000000u | (uint32_t(layer) << 16) | (uint32_t(y) << 8) | uint32_t(x);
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

static void init_surface(GuardedSurface2DLayered& buf, cudaSurfaceObject_t surf) {
  (void)buf;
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
}

static int run_case(const char* mode_case) {
  GuardedSurface2DLayered buf;
  emu::Surface binding(cudaSurfaceType2DLayered, buf.payload.data(),
                       buf.payload.size() * sizeof(uint32_t), kStep, kWidth, kHeight, kLayers);
  cudaSurfaceObject_t surf = binding.object();
  init_surface(buf, surf);

  uint32_t out_ptr = 0xCAFEBABEu;
  uint32_t out_val = 0xCAFEBABEu;

  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    if (std::strcmp(mode_case, "clamp_x_high") == 0 ||
        std::strcmp(mode_case, "corrupt_suffix_guard") == 0) {
      surf2DLayeredread(&out_ptr, surf, kHighOobXBytes, kValidY, kValidLayer, cudaBoundaryModeClamp);
      out_val = surf2DLayeredread<uint32_t>(surf, kHighOobXBytes, kValidY, kValidLayer, cudaBoundaryModeClamp);
    } else if (std::strcmp(mode_case, "wrong_layer_clamp") == 0) {
      surf2DLayeredread(&out_ptr, surf, kHighOobXBytes, kValidY, kWrongLayer, cudaBoundaryModeClamp);
      out_val = surf2DLayeredread<uint32_t>(surf, kHighOobXBytes, kValidY, kWrongLayer, cudaBoundaryModeClamp);
    } else if (std::strcmp(mode_case, "zero_substitution") == 0) {
      surf2DLayeredread(&out_ptr, surf, kHighOobXBytes, kValidY, kValidLayer, cudaBoundaryModeZero);
      out_val = surf2DLayeredread<uint32_t>(surf, kHighOobXBytes, kValidY, kValidLayer, cudaBoundaryModeZero);
    } else {
      std::fprintf(stderr, "unknown case: %s\n", mode_case);
      std::exit(2);
    }
  });

  if (std::strcmp(mode_case, "corrupt_suffix_guard") == 0) {
    buf.suffix[0] ^= 0x01u;
  }

  for (int layer = 0; layer < kLayers; ++layer) {
    for (int y = 0; y < kHeight; ++y) {
      for (int x = 0; x < kWidth; ++x) {
        const int idx = (layer * kHeight + y) * kWidth + x;
        if (buf.payload[idx] != seed_word(x, y, layer)) {
          std::fprintf(stderr, "backing payload mutated at (%d,%d,%d)\n", x, y, layer);
          return 3;
        }
      }
    }
  }
  if (!buf.guards_intact()) {
    std::fprintf(stderr, "guard byte corruption detected\n");
    return 4;
  }

  std::printf("case=%s dims=%dx%dx%d last_legal_x_bytes=%d high_oob_x_bytes=%d y=%d layer=%d "
              "out_ptr=%08x out_val=%08x guards_intact=1 ",
              mode_case, kWidth, kHeight, kLayers, kLastLegalXBytes, kHighOobXBytes,
              kValidY, std::strcmp(mode_case, "wrong_layer_clamp") == 0 ? kWrongLayer : kValidLayer,
              out_ptr, out_val);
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
