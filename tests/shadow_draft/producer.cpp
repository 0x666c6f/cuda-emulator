// Synthetic pitched rows. The reader owns the expected ranges and verdicts.
#include <array>
#include <cstdio>
#include <limits>

#include "api.h"
#include "cuda_builtins.h"

namespace {
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
constexpr unsigned rows = 2, logits = 512, scratch = 64, pitch = logits + scratch;
constexpr unsigned guard = 16;
alignas(128) thread_local unsigned char shared[4096];

enum class Case { zero, last, scratch_only, ramp };

template <size_t N>
bool emit(const std::array<float, N>& words) {
  return std::fwrite(words.data(), sizeof(float), N, stdout) == N;
}

bool capture(Case which) {
  std::array<float, rows * pitch + 2 * guard> raw;
  std::array<float, rows * logits + 2 * guard> packed, control;
  raw.fill(-4096.0f);
  packed.fill(-8192.0f);
  control.fill(-16384.0f);

  emu::run_grid(rows, 32, 0, [&] {
    const unsigned row = blockIdx.x;
    for (unsigned col = threadIdx.x; col < pitch; col += blockDim.x) {
      const unsigned index = row * pitch + col;
      float value = 0.0f;
      if (which == Case::last && row == rows - 1 && col == logits - 1)
        value = 1.0f;
      if (which == Case::scratch_only && row == 0 && col >= logits)
        value = -std::numeric_limits<float>::infinity();
      if (which == Case::ramp) value = static_cast<float>(index + 1);
      raw[guard + index] = value;
    }
  });

  // Gather twice from the same completed launch. The control forgets the scratch stride.
  auto gather = [&](unsigned stride, auto& out) {
    emu::run_grid(rows, 32, 0, [&] {
      const unsigned row = blockIdx.x;
      for (unsigned col = threadIdx.x; col < logits; col += blockDim.x)
        out[guard + row * logits + col] = raw[guard + row * stride + col];
    });
  };
  gather(pitch, packed);
  gather(logits, control);
  return emit(raw) && emit(packed) && emit(control);
}
}  // namespace

int main() {
  emu::require_build();
  emu::shared_region(shared, sizeof shared);
  for (auto which : {Case::zero, Case::last, Case::scratch_only, Case::ramp})
    if (!capture(which)) return 1;
  return std::fflush(stdout) == 0 ? 0 : 1;
}
