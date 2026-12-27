/* decode.inc: the consumer's k03_linear.cu, unchanged (ROUTE_SOURCE), for tests/k03_primitives/kernel.cpp. Of its kernels only
 * k_linear_decode<W_INT4> is launched, and only on numbers for which its result does not depend on what is not known:
 *
 *   - whether nvcc fuses `tot += s * (c - z * sx)`, and how
 *   - the order and the rounding in which the tensor core adds the products of an FP16 mma
 *
 * Any other launch ends the process before its first thread. The merged launches.h logs and refuses. */
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#define ROUTE_ANY_RANGES /* its other guard is about k_linear_u4 */
#include "../k13_k03_route/launches.h"
#include "../../emu/mma_exact.h"

/* The adapter's FP16 mma, counted. -DDECODE_EXACT_MMA: emu/mma_exact.h, which adds in integers. */
static inline void decode_mma(float c[4], const uint32_t a[4], const uint32_t b[2]) {
  route_log.mma_lanes++;
#ifdef DECODE_EXACT_MMA
  emu::mma_exact::fp16(c, a, b);
#else
  emu::mma_fp16(c, a, b);
#endif
}
#undef mma_m16n8k16
#define mma_m16n8k16 decode_mma

static bool decode_is_int4(const void* kernel);

/* The lowest bit of a finite number other than 0 */
static double decode_unit(float v) {
  int e;
  const double m = std::frexp(std::fabs((double)v), &e);
  return std::ldexp(1.0, e - 24 + __builtin_ctz((unsigned)std::ldexp(m, 24)));
}

/* For each output: S = sum of |s| (code + z) |x| over all columns, and u = the lowest bit any product s x can have. Every sum
 * and every product on the way, in any order, fused or not, is a multiple of u and at most S. Below 2^24 u it is an FP32
 * number, and nothing is rounded. The FP64 sum is right: up to 2^53 u it is exact, and above it stays above.
 * No number may be subnormal, as PTX does not say what an mma does with those. */
template <class P>
static void decode_domain(const P& p) {
#ifndef DECODE_ANY_INPUT
  const std::string name = "k_linear_decode<W_INT4> with ";
  const uint32_t groups = p.k / 32u, first = p.row_sel == SPK_ROWS_COMMIT ? p.ctl->commit_row : 0u;
  if (p.epilogue != SPK_EPI_F32) route_refuse(name + "another epilogue");
  std::vector<double> x(p.k), low(groups);
  for (uint32_t m = 0; m < p.m; m++) {
    std::fill(low.begin(), low.end(), std::numeric_limits<double>::infinity());
    for (uint32_t c = 0; c < p.k; c++) {
      const float v = bf16_to_f32(p.x[(uint64_t)(first + m) * p.k + c]);
      if (!std::isfinite(v)) route_refuse(name + "an activation that is not finite");
      if (v != 0.0f && (std::fabs(v) < 0x1p-14f || f16_to_f32(f32_to_f16(v)) != v)) route_refuse(name + "an activation that is no normal FP16 number");
      x[c] = std::fabs(v);
      if (v != 0.0f) low[c / 32u] = std::fmin(low[c / 32u], decode_unit(v));
    }
    for (uint32_t row = 0; row < p.n; row++) {
      const uint32_t r = row % 16u;
      const uint8_t* tile = p.w + (uint64_t)(row / 16u) * p.stride;
      double sum = 0, unit = std::numeric_limits<double>::infinity();
      for (uint32_t g = 0; g < groups; g++) {
        const float s = bf16_to_f32(((const uint16_t*)(tile + 256ull * groups))[g * 16u + r]);
        if (!std::isfinite(s) || (s != 0.0f && std::fabs(s) < 0x1p-126f)) route_refuse(name + "a scale that is no normal number");
        const uint32_t z = tile[288ull * groups + 8u * g + r / 2u] >> (4u * (r % 2u)) & 15u;
        double part = 0;
        for (uint32_t c = 32u * g; c < 32u * g + 32u; c++) {
          const uint32_t word = ((const uint32_t*)tile)[c / 16u * 32u + 4u * (r % 8u) + c % 8u / 2u];
          part += ((word >> (4u * (c % 2u + 2u * (r / 8u) + 4u * (c % 16u / 8u))) & 15u) + z) * x[c];
        }
        sum += std::fabs((double)s) * part;
        if (s != 0.0f && std::isfinite(low[g])) unit = std::fmin(unit, decode_unit(s) * low[g]);
      }
      if (!(sum < 0x1p24 * unit)) route_refuse(name + "sums that FP32 may have to round");
      if (unit < 0x1p-126 || sum >= 0x1p127) route_refuse(name + "sums out of FP32's range");
    }
  }
#endif
}

/* As kernel.inc, with the two checks before it. LinP is the consumer's. */
template <class... K, class... A>
static void decode_launch(const char* call, SpkRt* rt, void (*kernel)(K...), dim3 grid, dim3 block, size_t smem, const A&... args) {
  if (!strncmp(call, "rt, k_linear_decode<FMT>,", 25)) {
    if constexpr (sizeof...(A) == 1) {
      if (!decode_is_int4((const void*)kernel)) route_refuse("k_linear_decode<W_MXFP8>");
      (decode_domain(args), ...);
    }
  }
  route_launch("k_linear_decode<FMT>", REGION, call, rt, kernel, grid, block, smem, args...);
}
#undef spk_launch
#define spk_launch(...) decode_launch(#__VA_ARGS__, __VA_ARGS__)
#define spk_launch_alone spk_launch

#include ROUTE_SOURCE

static bool decode_is_int4(const void* kernel) { return kernel == (const void*)k_linear_decode<W_INT4>; }
