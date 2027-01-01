#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "api.h"
#include "cuda_builtins.h"
#include <cuda_runtime.h>

namespace {

constexpr int kWidth = 6;
constexpr int kStep = int(sizeof(uint32_t));
constexpr int kProbes = 4;
// First legal byte, first negative aligned word, one word farther, and INT_MIN.
constexpr int kProbeX[kProbes] = {0, -4, -8, int(0x80000000u)};
constexpr const char* kNames[kProbes] = {"x0", "xm4", "xm8", "xmin"};
constexpr int kGuardBytes = 16;
constexpr uint8_t kPrefixByte = 0x1Du;
constexpr uint8_t kSuffixByte = 0xD1u;

constexpr uint32_t seed_word(int x) { return 0xA1D00000u | uint32_t(x); }

struct Guarded1D {
  alignas(16) std::array<uint8_t, kGuardBytes> prefix{};
  alignas(16) std::array<uint32_t, kWidth> payload{};
  alignas(16) std::array<uint8_t, kGuardBytes> suffix{};

  Guarded1D() {
    prefix.fill(kPrefixByte);
    suffix.fill(kSuffixByte);
  }

  bool guards_intact() const {
    for (uint8_t b : prefix) if (b != kPrefixByte) return false;
    for (uint8_t b : suffix) if (b != kSuffixByte) return false;
    return true;
  }
};

int run_case(const char* mode_case) {
  const bool zero = !std::strcmp(mode_case, "baseline") || !std::strcmp(mode_case, "corrupt_prefix_guard");
  if (!zero && std::strcmp(mode_case, "clamp_substitution")) {
    std::fprintf(stderr, "unknown case: %s\n", mode_case);
    return 2;
  }
  Guarded1D buf;
  emu::Surface binding(cudaSurfaceType1D, buf.payload.data(), sizeof buf.payload, kStep, kWidth);
  cudaSurfaceObject_t surf = binding.object();
  uint32_t out[2 * kProbes];
  for (uint32_t& v : out) v = 0xDEADBEEFu;

  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    for (int x = 0; x < kWidth; ++x) surf1Dwrite(seed_word(x), surf, x * kStep, cudaBoundaryModeTrap);
  });
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x != 0) return;
    for (int i = 0; i < kProbes; ++i) {
      if (zero) {
        surf1Dread(&out[2 * i], surf, kProbeX[i], cudaBoundaryModeZero);
        out[2 * i + 1] = surf1Dread<uint32_t>(surf, kProbeX[i], cudaBoundaryModeZero);
      } else {
        surf1Dread(&out[2 * i], surf, kProbeX[i], cudaBoundaryModeClamp);
        out[2 * i + 1] = surf1Dread<uint32_t>(surf, kProbeX[i], cudaBoundaryModeClamp);
      }
    }
  });

  if (!std::strcmp(mode_case, "corrupt_prefix_guard")) buf.prefix[kGuardBytes - 1] ^= 0x01u;
  if (!buf.guards_intact()) {
    std::fprintf(stderr, "guard byte corruption detected\n");
    return 4;
  }
  for (int x = 0; x < kWidth; ++x) {
    if (buf.payload[x] != seed_word(x)) {
      std::fprintf(stderr, "backing mutated at x=%d: got %08x want %08x\n", x, buf.payload[x], seed_word(x));
      return 3;
    }
  }

  std::printf("case=%s width=%d", mode_case, kWidth);
  for (int i = 0; i < kProbes; ++i)
    std::printf(" %s_ptr=%08x %s_val=%08x", kNames[i], out[2 * i], kNames[i], out[2 * i + 1]);
  std::printf(" guards_intact=1 payload=");
  for (int x = 0; x < kWidth; ++x) std::printf("%s%08x", x ? "," : "", buf.payload[x]);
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
