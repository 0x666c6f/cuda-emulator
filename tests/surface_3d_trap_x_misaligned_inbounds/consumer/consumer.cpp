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
constexpr int kDepth = 3;
constexpr int kCells = kWidth * kHeight * kDepth;   // 18 words = 72 bytes
constexpr int kStep = int(sizeof(uint32_t));
constexpr int kAlignedCol = 1;                      // 0 <= 1 < 3 (in bounds)
constexpr int kAlignedXBytes = kAlignedCol * kStep; // 4 bytes (aligned)
constexpr int kMisalignedXBytes = kAlignedXBytes + 1;  // 5 bytes (in bounds: 0 <= 5 < 12, misaligned)
constexpr int kValidY = 1;                          // 0 <= 1 < 2 (in bounds)
constexpr int kValidZ = 1;                          // 0 <= 1 < 3 (in bounds)
constexpr int kTargetIdx = (kValidZ * kHeight + kValidY) * kWidth + kAlignedCol;  // 10
constexpr int kGuardBytes = 16;
constexpr uint8_t kPrefixByte = 0xE5u;
constexpr uint8_t kSuffixByte = 0x5Eu;
constexpr uint32_t kWriteValue = 0xC0DE0321u;

static constexpr uint32_t seed_word(int x, int y, int z) {
  return 0xB9000000u | (uint32_t(z) << 16) | (uint32_t(y) << 8) | uint32_t(x);
}

struct GuardedSurface3D {
  alignas(16) std::array<uint8_t, kGuardBytes> prefix{};
  alignas(16) std::array<uint32_t, kCells> payload{};
  alignas(16) std::array<uint8_t, kGuardBytes> suffix{};

  GuardedSurface3D() {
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

static int run_baseline(bool corrupt_prefix_guard) {
  GuardedSurface3D buf;
  emu::Surface binding(cudaSurfaceType3D, buf.payload.data(),
                       buf.payload.size() * sizeof(uint32_t), kStep, kWidth, kHeight, kDepth);
  cudaSurfaceObject_t surf = binding.object();

  std::array<uint32_t, kCells> read_ptr{};
  std::array<uint32_t, kCells> read_val{};

  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    for (int z = 0; z < kDepth; ++z) {
      for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
          surf3Dwrite(seed_word(x, y, z), surf, x * kStep, y, z, cudaBoundaryModeTrap);
        }
      }
    }
    for (int z = 0; z < kDepth; ++z) {
      for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
          const int idx = (z * kHeight + y) * kWidth + x;
          surf3Dread(&read_ptr[idx], surf, x * kStep, y, z, cudaBoundaryModeTrap);
          read_val[idx] = surf3Dread<uint32_t>(surf, x * kStep, y, z, cudaBoundaryModeTrap);
        }
      }
    }
  });

  if (corrupt_prefix_guard) {
    buf.prefix[kGuardBytes - 1] ^= 0x01u;
  }

  for (int z = 0; z < kDepth; ++z) {
    for (int y = 0; y < kHeight; ++y) {
      for (int x = 0; x < kWidth; ++x) {
        const int idx = (z * kHeight + y) * kWidth + x;
        const uint32_t want = seed_word(x, y, z);
        if (buf.payload[idx] != want || read_ptr[idx] != want || read_val[idx] != want) {
          std::fprintf(stderr, "baseline mismatch at (%d,%d,%d)\n", x, y, z);
          return 3;
        }
      }
    }
  }
  if (!buf.guards_intact()) {
    std::fprintf(stderr, "guard byte corruption detected\n");
    return 4;
  }

  std::printf("baseline_ok=1 guards_intact=1 dims=%dx%dx%d aligned_x_bytes=%d misaligned_x_bytes=%d y=%d z=%d ",
              kWidth, kHeight, kDepth, kAlignedXBytes, kMisalignedXBytes, kValidY, kValidZ);
  print_words("payload", buf.payload);
  std::printf(" ");
  print_words("read_ptr", read_ptr);
  std::printf(" ");
  print_words("read_val", read_val);
  std::printf("\n");
  return 0;
}

static int run_case(const char* mode_case) {
  GuardedSurface3D buf;
  emu::Surface binding(cudaSurfaceType3D, buf.payload.data(),
                       buf.payload.size() * sizeof(uint32_t), kStep, kWidth, kHeight, kDepth);
  cudaSurfaceObject_t surf = binding.object();

  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    for (int z = 0; z < kDepth; ++z) {
      for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
          surf3Dwrite(seed_word(x, y, z), surf, x * kStep, y, z, cudaBoundaryModeTrap);
        }
      }
    }
  });

  uint32_t out = 0xCAFEBABEu;

  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    if (std::strcmp(mode_case, "misaligned_write_explicit") == 0) {
      surf3Dwrite(kWriteValue, surf, kMisalignedXBytes, kValidY, kValidZ, cudaBoundaryModeTrap);
    } else if (std::strcmp(mode_case, "misaligned_read_ptr_explicit") == 0) {
      surf3Dread(&out, surf, kMisalignedXBytes, kValidY, kValidZ, cudaBoundaryModeTrap);
    } else if (std::strcmp(mode_case, "misaligned_read_val_explicit") == 0) {
      out = surf3Dread<uint32_t>(surf, kMisalignedXBytes, kValidY, kValidZ, cudaBoundaryModeTrap);
    } else if (std::strcmp(mode_case, "misaligned_write_default") == 0) {
      surf3Dwrite(kWriteValue, surf, kMisalignedXBytes, kValidY, kValidZ);
    } else if (std::strcmp(mode_case, "misaligned_read_ptr_default") == 0) {
      surf3Dread(&out, surf, kMisalignedXBytes, kValidY, kValidZ);
    } else if (std::strcmp(mode_case, "misaligned_read_val_default") == 0) {
      out = surf3Dread<uint32_t>(surf, kMisalignedXBytes, kValidY, kValidZ);
    } else if (std::strcmp(mode_case, "misaligned_clamp_write") == 0) {
      surf3Dwrite(kWriteValue, surf, kMisalignedXBytes, kValidY, kValidZ, cudaBoundaryModeClamp);
    } else if (std::strcmp(mode_case, "misaligned_zero_read") == 0) {
      surf3Dread(&out, surf, kMisalignedXBytes, kValidY, kValidZ, cudaBoundaryModeZero);
    } else if (std::strcmp(mode_case, "aligned_control_write") == 0) {
      surf3Dwrite(kWriteValue, surf, kAlignedXBytes, kValidY, kValidZ, cudaBoundaryModeTrap);
    } else if (std::strcmp(mode_case, "aligned_control_read") == 0) {
      out = surf3Dread<uint32_t>(surf, kAlignedXBytes, kValidY, kValidZ, cudaBoundaryModeTrap);
    } else {
      std::fprintf(stderr, "unknown case: %s\n", mode_case);
      std::exit(2);
    }
  });

  std::printf("completed case=%s out=%08x slice1_y1_x1_cell=%08x guards_intact=%d ",
              mode_case, out, buf.payload[kTargetIdx], buf.guards_intact() ? 1 : 0);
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
  if (std::strcmp(argv[1], "baseline") == 0) return run_baseline(false);
  if (std::strcmp(argv[1], "corrupt_prefix_guard") == 0) return run_baseline(true);
  return run_case(argv[1]);
}
