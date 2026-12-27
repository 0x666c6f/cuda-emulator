// SPDX-License-Identifier: Apache-2.0
#include <cfenv>
#include <cstdio>
#include <cstring>
#include <type_traits>

#define SPK_L2HINT_K03 0
#define SPARKPLUG_EMU_INT_AS_FLOAT
#define SPARKPLUG_EMU_TRAP
#include "cuda_emu.h"  // adapters/sparkplug
#include "api.h"
#include "launch_ex.h"

namespace {
alignas(128) thread_local uint32_t smem[32768];
unsigned calls;

template <class... K, class... A>
void checked_launch(SpkRt*, void (*)(K...), dim3, dim3, size_t, A&&...);
}  // namespace

#undef spk_launch
#define spk_launch checked_launch
#include "k03_linear.cu"

namespace {
constexpr unsigned M = 2, N = 16, Kdim = 256, G = Kdim / 32;

template <class... K, class... A>
void checked_launch(SpkRt* rt, void (*kernel)(K...), dim3 grid, dim3 block, size_t bytes, A&&... args) {
  if constexpr (std::is_same_v<decltype(kernel), void (*)(LinP)>) {
    const LinP& p = (args, ...);
    if (kernel == k_linear_decode<W_INT4> && !calls && p.ksplit == 2 && p.m == M && p.n == N && p.k == Kdim &&
        p.epilogue == SPK_EPI_F32 && p.row_sel == SPK_ROWS_ALL && !p.add && !p.ctl &&
        grid.x == 1 && grid.y == 1 && grid.z == 1 && block.x == 256 && block.y == 1 && block.z == 1 &&
        bytes == decode_smem(W_INT4, 2, M, Kdim)) {
      ++calls;
      return emu::launch(rt, kernel, grid, block, bytes, p);
    }
  }
  emu::stop("unexpected K03 decode route");
}

// Only the first weight of groups 0 and 1 is populated. Group 0 has zero point 0.
struct Row {
  uint8_t prior, code, zero, numerator;
};
static_assert(sizeof(Row) == 4);
constexpr uint16_t delta[M] = {0x3980, 0xb980};  // BF16 +/- 2^-12

// Companion arithmetic only. Never substituted into the kernel.
float chain(Row w, unsigned m, bool inner, bool outer) {
  const float scale = w.numerator * 0x1p-7f;
  const float prior = w.prior * 1024.0f * scale;
  const float c = w.code * 1024.0f, sx = 1024.0f + bf16_to_f32(delta[m]);
  const float t = inner ? emu::fma_rn(-float(w.zero), sx, c) : c - w.zero * sx;
  return outer ? emu::fma_rn(scale, t, prior) : scale * t + prior;
}
}  // namespace

int main(int argc, char** argv) {
  const bool other_split = argc == 2 && !strcmp(argv[1], "other-split");
  if (argc == 2 && !strcmp(argv[1], "upward")) {
    if (std::fesetround(FE_UPWARD)) return 1;
  } else if (argc != 1 && !other_split) return 1;
  if (std::fegetround() != FE_TONEAREST) return 2;
  emu::require_build();
  Row rows[N];
  if (fread(rows, 1, sizeof rows, stdin) != sizeof rows || getchar() != EOF) return 3;
  alignas(128) uint8_t tile[2432]{};  // 8 * 296 bytes rounded up to 128
  for (unsigned r = 0; r < N; ++r) {
    const auto [prior, code, zero, numerator] = rows[r];
    if (prior > 15 || code > 15 || zero > 15 || numerator < 128) return 4;
    const unsigned offset = (r % 8) * 16 + r / 8;
    tile[offset] = prior;
    tile[256 + offset] = code;
    tile[G * 288 + 8 + r / 2] |= zero << (4 * (r % 2));
    for (unsigned g = 0; g < G; ++g) {
      const uint16_t scale = 0x3f80 + numerator - 128;
      memcpy(tile + G * 256 + 2 * (g * N + r), &scale, sizeof scale);
    }
  }
  alignas(128) uint16_t x[M][Kdim]{};
  for (unsigned m = 0; m < M; ++m) {
    x[m][0] = x[m][32] = 0x4480;  // BF16 1024
    x[m][33] = delta[m];
  }
  struct {
    uint64_t before;
    float y[M][N];
    uint64_t after;
  } output{71, {}, 72};
  memset(output.y, 0xff, sizeof output.y);
  SpkRt rt{};
  rt.sm_count = 48;
  SpkLinearArgs a{};
  a.w.dev = tile;
  a.w.format = SPK_FMT_INT4G32_T16;
  a.w.n = N;
  a.w.k = Kdim;
  a.w.bytes = sizeof tile;
  a.w.stride_bytes = sizeof tile;
  a.x = x;
  a.y = output.y;
  a.rows = M;
  a.ksplit = other_split ? 4 : 2;
  a.epilogue = SPK_EPI_F32;
  a.row_sel = SPK_ROWS_ALL;
  emu::weights(tile, sizeof tile);
  emu::shared_region(smem, sizeof smem);
  if (spk_k_linear_decode(&rt, &a) != SPK_OK || calls != 1 || output.before != 71 || output.after != 72) return 5;
  for (unsigned m = 0; m < M; ++m) {
    for (unsigned r = 0; r < N; ++r) {
      const Row w = rows[r];
      const float values[] = {output.y[m][r], chain(w, m, false, true), chain(w, m, true, false), chain(w, m, true, true)};
      if (fwrite(values, sizeof(float), 4, stdout) != 4) return 6;
    }
  }
}
