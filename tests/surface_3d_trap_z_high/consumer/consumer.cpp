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
constexpr int kCells = kWidth * kHeight * kDepth;  // 18 words = 72 bytes
constexpr int kStep = int(sizeof(uint32_t));
constexpr int kValidCol = 1;                       // 0 <= 1 < 3 (in bounds)
constexpr int kValidXBytes = kValidCol * kStep;    // 4 bytes
constexpr int kValidY = 1;                         // 0 <= 1 < 2 (in bounds)
constexpr int kLastLegalZ = kDepth - 1;            // 2
constexpr int kFirstIllegalZ = kDepth;             // 3 (trips Z only)
constexpr int kTargetIdx = (kLastLegalZ * kHeight + kValidY) * kWidth + kValidCol;  // 16
constexpr int kGuardBytes = 16;
constexpr uint8_t kPrefixByte = 0xE5u;
constexpr uint8_t kSuffixByte = 0x5Eu;
constexpr uint32_t kOobValue = 0xC0DEF00Du;

static constexpr uint32_t seed_word(int x, int y, int z) {
  return 0x53000000u | (uint32_t(z) << 16) | (uint32_t(y) << 8) | uint32_t(x);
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

static int run_baseline(bool corrupt_suffix_guard) {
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

  if (corrupt_suffix_guard) {
    // Fault control: corrupt the first suffix guard byte right past slice z = depth - 1.
    buf.suffix[0] ^= 0x01u;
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

  std::printf("baseline_ok=1 guards_intact=1 dims=%dx%dx%d x_bytes=%d y=%d last_legal_z=%d first_illegal_z=%d ",
              kWidth, kHeight, kDepth, kValidXBytes, kValidY, kLastLegalZ, kFirstIllegalZ);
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
    if (std::strcmp(mode_case, "trap_write_explicit") == 0) {
      surf3Dwrite(kOobValue, surf, kValidXBytes, kValidY, kFirstIllegalZ, cudaBoundaryModeTrap);
    } else if (std::strcmp(mode_case, "trap_read_ptr_explicit") == 0) {
      surf3Dread(&out, surf, kValidXBytes, kValidY, kFirstIllegalZ, cudaBoundaryModeTrap);
    } else if (std::strcmp(mode_case, "trap_read_val_explicit") == 0) {
      out = surf3Dread<uint32_t>(surf, kValidXBytes, kValidY, kFirstIllegalZ, cudaBoundaryModeTrap);
    } else if (std::strcmp(mode_case, "trap_write_default") == 0) {
      surf3Dwrite(kOobValue, surf, kValidXBytes, kValidY, kFirstIllegalZ);
    } else if (std::strcmp(mode_case, "trap_read_ptr_default") == 0) {
      surf3Dread(&out, surf, kValidXBytes, kValidY, kFirstIllegalZ);
    } else if (std::strcmp(mode_case, "trap_read_val_default") == 0) {
      out = surf3Dread<uint32_t>(surf, kValidXBytes, kValidY, kFirstIllegalZ);
    } else if (std::strcmp(mode_case, "wrong_boundary_clamp_write") == 0) {
      surf3Dwrite(kOobValue, surf, kValidXBytes, kValidY, kFirstIllegalZ, cudaBoundaryModeClamp);
    } else if (std::strcmp(mode_case, "wrong_boundary_zero_read") == 0) {
      surf3Dread(&out, surf, kValidXBytes, kValidY, kFirstIllegalZ, cudaBoundaryModeZero);
    } else if (std::strcmp(mode_case, "wrong_axis_last_legal_z") == 0) {
      surf3Dwrite(kOobValue, surf, kValidXBytes, kValidY, kLastLegalZ, cudaBoundaryModeTrap);
    } else {
      std::fprintf(stderr, "unknown case: %s\n", mode_case);
      std::exit(2);
    }
  });

  std::printf("completed case=%s out=%08x slice2_cell=%08x guards_intact=%d ",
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
  if (std::strcmp(argv[1], "corrupt_suffix_guard") == 0) return run_baseline(true);
  return run_case(argv[1]);
}
