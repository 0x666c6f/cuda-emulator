// Synthetic row-major MXFP8 matrix times one BF16 vector. This is a scalar
// instruction test, with no tensor instruction or device-specific layout.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "api.h"
#include "sqrt_bf16_rn.h"
#include "tensor_inputs.h"
#include "cuda_builtins.h"

namespace {
constexpr int rows = 8, groups = 33, width = 32;
struct Weights {
  uint8_t code[rows][groups][width];
  uint8_t scale[rows][groups];
};
struct Input {
  Weights w;
  uint16_t x[groups][width], residual[rows];
};
struct Trace {
  uint32_t partial[groups], total;
  uint16_t rounded, output;
};
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && sizeof(Input) == 10840 &&
              sizeof(Trace) == 140);
enum Mode { normal, early_scale, reverse_groups, reverse_terms, late_round };
alignas(128) thread_local float shared[groups + 4096 / sizeof(float)];

float widen(uint16_t h) { return __uint_as_float(uint32_t(h) << 16); }

float dot(const Input& in, int row, int g, Mode mode) {
  const uint8_t e = __ldg(&in.w.scale[row][g]);
  if (e < 1 || e > 247) emu::stop("scale outside finite online range");
  const float scale = __uint_as_float(uint32_t(e) << 23);
  const uint8_t* codes = in.w.code[row][g];
  float sum = 0;
  for (int j = 0; j < width; j += 2) {
    const int c = mode == reverse_terms ? width - 2 - j : j;
    const uint32_t pair = __ldg(codes + c) | (uint32_t(__ldg(codes + c + 1)) << 8);
    const uint32_t wide = emu::tensor_inputs::e4m3x2_to_bf16x2(pair);
    for (int k = 0; k < 2; ++k) {
      const int i = mode == reverse_terms ? 1 - k : k;
      float w = widen(uint16_t(wide >> (16 * i)));
      if (mode == early_scale) w = __fmul_rn(w, scale);
      sum = __fadd_rn(sum, __fmul_rn(w, widen(in.x[g][c + i])));
    }
  }
  return mode == early_scale ? sum : __fmul_rn(sum, scale);
}

void reduce(const Input& in, Trace* traces, Mode mode) {
  const int row = blockIdx.x, lane = threadIdx.x;
  // Thread 32 publishes the last group to thread 0 across a warp boundary.
  if (lane < groups) shared[lane] = dot(in, row, lane, mode);
  __syncthreads();
  if (lane != 0) return;
  Trace& t = traces[row];
  float total = 0;
  for (int i = 0; i < groups; ++i) {
    const int g = mode == reverse_groups ? groups - 1 - i : i;
    t.partial[g] = __float_as_uint(shared[g]);
    total = __fadd_rn(total, shared[g]);
  }
  t.total = __float_as_uint(total);
  t.rounded = emu::bf16_rn(total);
  const float base = mode == late_round ? total : widen(t.rounded);
  t.output = emu::bf16_rn(__fadd_rn(base, widen(in.residual[row])));
}
}  // namespace

int main() {
  Input in;
  if (std::fread(&in, 1, sizeof in, stdin) != sizeof in || std::fgetc(stdin) != EOF || std::ferror(stdin)) return 2;
  for (const auto& group : in.x)
    for (uint16_t h : group)
      if ((h & 0x7f80) == 0x7f80) return 3;
  for (uint16_t h : in.residual)
    if ((h & 0x7f80) == 0x7f80) return 3;

  const Input saved = in;
  emu::require_build();
  emu::weights(&in.w, sizeof in.w);
  emu::shared_region(shared, sizeof shared);
  const Mode modes[] = {normal, early_scale, reverse_groups, reverse_terms, late_round};
  for (Mode mode : modes) {
    Trace traces[rows];
    std::memset(traces, 0xa5, sizeof traces);
    emu::B.rng = 0x5ca1e;
    const uint64_t before = emu::launch_count();
    emu::run_grid(rows, 64, groups * sizeof(float), [&] { reduce(in, traces, mode); });
    if (emu::launch_count() != before + 1 || std::memcmp(&saved, &in, sizeof in)) return 4;
    if (std::fwrite(traces, 1, sizeof traces, stdout) != sizeof traces) return 5;
  }
  return std::fflush(stdout) ? 6 : 0;
}
