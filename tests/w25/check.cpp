// SPDX-License-Identifier: Apache-2.0
#include "api.h"
#include "cuda_builtins.h"
#include "w25.h"

namespace {
using emu::w25::Rounding;
using U = uint32_t;
struct Input {
  U codes[16][4];
  uint16_t scales[16];
  uint16_t x[8][64];
};
static_assert(sizeof(Input) == 1312);
Input groups[16];
alignas(128) U guard[1024];
U out[17][16][8];

template <Rounding mode>
void tile(int parts) {
  const int t = threadIdx.x;
  const int lane = t % 32, r = lane / 4, col = 2 * (lane % 4);
  const int begin = (t / 32) * 4;
  float total[4] = {};
  for (int g = begin; g < begin + 4; ++g) {
    const Input& data = groups[g];
    U codes[2][4], x[4][2];
    const uint16_t scales[2] = {data.scales[r], data.scales[r + 8]};
    for (int k = 0; k < 4; ++k) {
      for (int half = 0; half < 2; ++half) {
        codes[half][k] = data.codes[r + 8 * half][k];
        const uint16_t* v = data.x[r] + 16 * k + 8 * half + col;
        x[k][half] = v[0] | (U(v[1]) << 16);
      }
    }
    emu::w25::group<mode>(total, codes, scales, x);
    for (int j = 0; j < 4; ++j) out[g][r + 8 * (j / 2)][col + j % 2] = __float_as_uint(total[j]);
  }
  __syncthreads();
  // W2 adds four warp results in partition order.
  if (parts == 4 && t < 32) {
    for (int j = 0; j < 4; ++j) {
      float sum = 0;
      for (int g = 3; g < 16; g += 4) sum += __uint_as_float(out[g][r + 8 * (j / 2)][col + j % 2]);
      out[16][r + 8 * (j / 2)][col + j % 2] = __float_as_uint(sum);
    }
  }
}

template <Rounding mode>
void run(int parts) {
  memset(out, 0xee, sizeof out);
  emu::run_grid(1, 32 * parts, 0, [=] { tile<mode>(parts); });
  const size_t count = 4 * parts + (parts == 4);
  if (fwrite(out, sizeof out[0], count, stdout) != count) emu::stop("short W25 output");
}
}  // namespace

int main(int argc, char**) {
  emu::require_build();
  emu::shared_region(guard, sizeof guard);
  if (argc != 1) {
    float sum[4] = {};
    U codes[2][4] = {}, x[4][2] = {};
    uint16_t scales[2] = {};
    emu::w25::group<Rounding::fused>(sum, codes, scales, x);
    return 1;
  }
  for (int parts : {1, 4}) {
    if (fread(groups, sizeof groups[0], 4 * parts, stdin) != size_t(4 * parts)) return 2;
    run<Rounding::fused>(parts);
    run<Rounding::separate>(parts);
  }
  return getchar() == EOF ? 0 : 2;
}
