// Single-grid numerical probe. Only the emulator produces results.
#include <cfenv>
#include <cstdio>
#include <cstring>
#include <limits>
#include "api.h"
#include "sqrt_bf16_rn.h"
#include "mma_gb10.h"
#include "cuda_builtins.h"

namespace {
using U = uint32_t;
static_assert(CUDA_EMULATOR_API == 1 && CUDA_EMULATOR_ABI == 2);
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__ && sizeof(float) == 4);
static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::digits == 53);
constexpr int bytesIn = 63520, bytesOut = 40224;
alignas(128) thread_local float part[8 + 1024]; // 32 bytes plus emulator guard

template<bool Split>
void rms(const U *in, U *out, int target) {
  const int t = threadIdx.x;
  float z[3], sq = 0;
  for (int k = 0; k < 3; ++k) {
    z[k] = t == target % 256 ? __uint_as_float(in[k]) : 0.0f;
    if constexpr (Split) sq = __fadd_rn(sq, __fmul_rn(z[k], z[k]));
    else sq = __fmaf_rn(z[k], z[k], sq);
  }
  for (int d = 16; d; d /= 2) sq = __fadd_rn(sq, __shfl_xor_sync(0xffffffffu, sq, d));
  if ((t & 31) == 0) part[t / 32] = sq;
  __syncthreads();
  float total = 0;
  for (int j = 0; j < 8; ++j) total = __fadd_rn(total, part[j]);
  if (t == 0) out[0] = __float_as_uint(total);
  const float v = __fadd_rn(__fdiv_rn(total, 768.0f), 1.0e-5f);
  const float inv = __fdiv_rn(1.0f, __fsqrt_rn(v));
  if (t == 0) out[1] = __float_as_uint(inv);
  for (int k = 0; k < 3; ++k) {
    const int col = t + 256 * k;
    const float weight = col == target ? __uint_as_float(in[3] << 16) : 1.0f;
    const uint16_t y = emu::bf16_rn(__fmul_rn(__fmul_rn(z[k], inv), weight));
    std::memcpy(reinterpret_cast<unsigned char *>(out + 2) + 2 * col, &y, sizeof y);
  }
  __syncthreads();
}

template<bool Half, int BA=0, int TA=0, int BB=0, int TB=0>
void tile(const U *in, U *out, int steps) {
  const int lane = threadIdx.x;
  float d[4] = {};
  for (int k = 0; k < steps; ++k) {
    const U *p = in + 256 * k + 8 * lane;
    if constexpr (Half) emu::mma_fp16(d, p, p + 4);
    else emu::mma_gb10::e4m3<BA, TA, BB, TB>(d, p, p + 4, p[6], p[7]);
    for (int j = 0; j < 4; ++j) {
      const int at = (lane / 4) * 8 + (lane % 4) * 2 + 64 * (j / 2) + j % 2;
      out[128 * k + at] = __float_as_uint(d[j]);
    }
  }
  for (int j = 0; j < 2; ++j)
    out[128 * steps + 32 * j + lane] = emu::bf16x2_rn(d[2*j+1], d[2*j]);
}

void witness(const U *x, U *y) {
  const int b = blockIdx.x;
  if (b < 2) {
    const int target = b == 0 ? 686 : 309;
    rms<false>(x + 4*b, y + 772*b, target);
    rms<true>(x + 4*b, y + 772*b + 386, target);
    return;
  }
  if (threadIdx.x >= 32) return;
  x += 8;
  y += 1544;
  if (b == 2) return tile<true>(x, y, 2);
  x += 512;
  y += 320;
  if (b <= 6) {
    x += 256*(b-3);
    y += 192*(b-3);
    switch (b) {
      case 3: return tile<false>(x,y,1);
      case 4: return tile<false,1,1,2,3>(x,y,1);
      case 5: return tile<false,3,0,1,2>(x,y,1);
      case 6: return tile<false,2,1,3,1>(x,y,1);
    }
  }
  tile<false>(x + 1024 + 3584*(b-7), y + 768 + 1856*(b-7), 14);
}
} // namespace

int main() {
  static U x[bytesIn/4], y[bytesOut/4], echo[bytesIn/4];
  if (std::fread(x,1,bytesIn,stdin) != bytesIn || std::fgetc(stdin) != EOF || std::ferror(stdin)) return 3;
  if (std::fegetround() != FE_TONEAREST) return 4;
  std::memcpy(echo,x,bytesIn);
  std::memset(y,0xa5,bytesOut);
  emu::require_build();
  emu::B.rng = 2115;
  emu::shared_region(part,sizeof part);
  emu::run_grid(11,256,32,[] { witness(x, y); });
  if (emu::launch_count() != 1 || std::memcmp(x,echo,bytesIn)) return 5;
  if (std::fwrite(y, 1, bytesOut, stdout) != bytesOut) return 6;
  return std::fflush(stdout) ? 6 : 0;
}
