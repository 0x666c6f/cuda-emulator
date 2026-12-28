// CPU kernel fixture. Inputs A[M,K], B[N,K] and C[M,N] have poisoned padding.
#include <cstdio>
#include <cstring>
#include <limits>
#include "api.h"
#include "mma_gb10.h"
#include "sqrt_bf16_rn.h"
#include "cuda_builtins.h"

namespace {
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && sizeof(float) == 4 &&
              std::numeric_limits<float>::is_iec559);
constexpr int M = 35, N = 29, K = 37;
constexpr int rows = 48, cols = 32, depth = 48;
constexpr int stride = cols + 4;  // two extra BF16s on each side of every row
using Word = uint32_t;
struct Input {
  float a[rows][depth], b[cols][depth], c[rows][cols];
};
struct Output {
  Word a[rows][depth / 2], b[cols][depth / 2];
  float prefix[depth / 16][rows][cols];
  uint16_t store[rows + 2][stride];
};
static_assert(sizeof(Input) == 4 * ((rows + cols) * depth + rows * cols));
static_assert(sizeof(Output) == 2 * ((rows + cols) * depth + (rows + 2) * stride)
                               + 4 * rows * cols * (depth / 16));
constexpr int smem = 16 * 16 * 2;
alignas(128) thread_local Word tile[(smem + 4096) / 4];

enum Fault { clean, lane_b, half_a, half_both, reset_c, unmask_k, reverse_d, spill_m, spill_n };

Word pair(const float* x, int k, bool live, bool swap, Fault fault) {
  const float lo = live && (k < K || fault == unmask_k) ? x[k] : 0;
  const float hi = live && (k + 1 < K || fault == unmask_k) ? x[k + 1] : 0;
  return swap ? emu::bf16x2_rn(lo, hi) : emu::bf16x2_rn(hi, lo);
}

void gemm(const Input& x, Output& y, Fault fault) {
  const int t = threadIdx.x, lane = t % 32, group = lane / 4, offset = 2 * (lane % 4);
  const int top = 16 * blockIdx.y, left = 16 * blockIdx.x + 8 * (t / 32);
  const int col = left + offset;
  float d[4];
  for (int j = 0; j < 4; ++j) {
    const int row = top + group + 8 * (j / 2), n = col + j % 2;
    d[j] = row < M && n < N ? x.c[row][n] : 0;
  }

  for (int base = 0; base < depth; base += 16) {
    // Both warps fill A. Each consumes all four 8x8 quadrants via ldmatrix.
    for (int p = t; p < 128; p += 64) {
      const int row = top + p / 8, k = base + 2 * (p % 8);
      tile[p] = pair(x.a[row], k, row < M, fault == half_a || fault == half_both, fault);
      if (blockIdx.x == 0) y.a[row][k / 2] = tile[p];
    }
    __syncthreads();
    Word a[4], b[2];
    emu::ldmatrix_x4(a, tile + (lane % 16) * 8 + (lane / 16) * 4);
    for (int j = 0; j < 2; ++j) {
      const int n = left + group;
      const int k = base + 8 * j + offset;
      b[j] = pair(x.b[n], k, n < N, fault == half_both, fault);
      if (fault == lane_b) b[j] = __shfl_xor_sync(0xffffffffu, b[j], 4);
      if (blockIdx.y == 0) y.b[n][k / 2] = b[j];
    }
    if (fault == reset_c && base != 0) {
      for (float& v : d) v = 0;
    }
    emu::mma_gb10::bf16(d, a, b);
    for (int j = 0; j < 4; ++j)
      y.prefix[base / 16][top + group + 8 * (j / 2)][col + j % 2] = d[j];
    __syncthreads();  // do not reuse A until both warps have consumed it
  }

  for (int j = 0; j < 4; j += 2) {
    const int row = top + group + 8 * (j / 2);
    if ((row >= M && fault != spill_m) || col >= N) continue;
    const Word out = fault == reverse_d ? emu::bf16x2_rn(d[j], d[j + 1])
                                        : emu::bf16x2_rn(d[j + 1], d[j]);
    // The final odd column owns only the low half. Never store its neighbour.
    std::memcpy(&y.store[row + 1][col + 2], &out, col + 1 < N || fault == spill_n ? 4 : 2);
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2 || std::strlen(argv[1]) != 1 || argv[1][0] < '0' || argv[1][0] > '8') return 2;
  const Fault fault = Fault(argv[1][0] - '0');
  static Input x, saved;
  static Output y;
  if (std::fread(&x, 1, sizeof x, stdin) != sizeof x || std::fgetc(stdin) != EOF || std::ferror(stdin)) return 3;
  saved = x;
  std::memset(&y, 0xa5, sizeof y);
  emu::require_build();
  emu::B.rng = 2145;
  emu::shared_region(tile, sizeof tile);
  emu::run_grid(dim3(cols / 16, rows / 16), 64, smem, [=] { gemm(x, y, fault); });
  if (emu::launch_count() != 1 || std::memcmp(&x, &saved, sizeof x)) return 4;
  if (std::fwrite(&y, 1, sizeof y, stdout) != sizeof y || std::fflush(stdout)) return 5;
}
