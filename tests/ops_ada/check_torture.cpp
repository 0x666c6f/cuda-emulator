// Torture Layer 2 verification against sanitized sm_89 captures across ALL 8 host FP environments
// (4 fesetround() modes x 2 FTZ/DAZ states on x86; 4 fesetround() modes elsewhere).
#include "api.h"
#include "ops_ada.h"

#include <cmath>
#include <fenv.h>
#include <fstream>
#include <stdint.h>
#include <stdio.h>
#include <string>

#if defined(__x86_64__) || defined(__i386__)
#include <pmmintrin.h>
#include <xmmintrin.h>
#define OPS_ADA_HAVE_MXCSR 1
#endif

namespace {
using emu::bits;
int failures = 0;

void expect(bool ok, const std::string& what) {
  if (!ok) fprintf(stderr, "ops_ada_torture: %s\n", what.c_str()), ++failures;
}

uint32_t ulp_dist(uint32_t a, uint32_t b) {
  auto ord = [](uint32_t u) -> int64_t {
    return (u & 0x80000000u) ? -static_cast<int64_t>(u & 0x7FFFFFFFu) : static_cast<int64_t>(u);
  };
  const int64_t d = ord(a) - ord(b);
  return static_cast<uint32_t>(d < 0 ? -d : d);
}

void set_ftz_daz(bool on) {
#ifdef OPS_ADA_HAVE_MXCSR
  _MM_SET_FLUSH_ZERO_MODE(on ? _MM_FLUSH_ZERO_ON : _MM_FLUSH_ZERO_OFF);
  _MM_SET_DENORMALS_ZERO_MODE(on ? _MM_DENORMALS_ZERO_ON : _MM_DENORMALS_ZERO_OFF);
#else
  (void)on;
#endif
}

bool is_sfu_exact_special(int k, uint32_t x, uint32_t want) {
  const uint32_t ax = x & 0x7FFFFFFFu, aw = want & 0x7FFFFFFFu;
  if (aw == 0x7F800000u || aw > 0x7F800000u) return true;  // Inf / NaN
  if (ax == 0u || ax >= 0x7F800000u) return true;          // +-0, +-Inf, NaN
  if (ax < 0x00800000u) return true;                       // subnormals (FTZ vs tanh passthrough)
  if (k == 6 && ax == 0x00800000u) return true;            // tanh(+-2^-126) = +-2^-126 non-FTZ
  if (k == 0 && (x == 0xC2FC0000u || x == 0xC2FC0002u || x == 0xC2FE0000u || x == 0x43000000u)) return true;
  if ((k == 4 || k == 5) && (ax == 0x7F7FFFFFu || ax == 0x4E6E6B28u || ax == 0x00800000u)) return true;
  return false;
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  if (argc != 2) return fprintf(stderr, "usage: ops_ada_torture tests/ops_ada\n"), 2;
  const std::string base = std::string(argv[1]) + "/";
  static const int kModes[4] = {FE_TONEAREST, FE_TOWARDZERO, FE_UPWARD, FE_DOWNWARD};
#ifdef OPS_ADA_HAVE_MXCSR
  const int n_fz = 2;
#else
  const int n_fz = 1;
#endif
  const int saved_rm = fegetround();
#ifdef OPS_ADA_HAVE_MXCSR
  const unsigned saved_fz = _MM_GET_FLUSH_ZERO_MODE();
  const unsigned saved_dz = _MM_GET_DENORMALS_ZERO_MODE();
#endif

  int d_cvt[4] = {}, d_rnd[16] = {}, d_f64[4] = {}, d_h2[5] = {}, d_b2[5] = {}, d_sfu[7] = {};
  for (int fz = 0; fz < n_fz; ++fz) {
    set_ftz_daz(fz != 0);
    for (int m : kModes) {
      fesetround(m);
      {
        std::ifstream f(base + "sm89_t_f32_cvt.txt");
        std::string t; int n = 0;
        if (!(f >> t >> n) || t != "f32_cvt_t" || n != 1720) emu::stop("bad sm89_t_f32_cvt.txt");
        for (int i = 0; i < n; ++i) {
          uint32_t hi, lo, h2, b2; unsigned e4, e5;
          if (!(f >> std::hex >> hi >> lo >> e4 >> e5 >> h2 >> b2 >> std::dec)) emu::stop("bad cvt row");
          d_cvt[0] += (emu::ops_ada::cvt_e4m3x2_rn_satfinite(bits<float>(hi), bits<float>(lo)) != e4);
          d_cvt[1] += (emu::ops_ada::cvt_e5m2x2_rn_satfinite(bits<float>(hi), bits<float>(lo)) != e5);
          d_cvt[2] += (emu::ops_ada::cvt_rn_f16x2_f32(bits<float>(hi), bits<float>(lo)) != h2);
          d_cvt[3] += (emu::ops_ada::cvt_rn_bf16x2_f32(bits<float>(hi), bits<float>(lo)) != b2);
        }
      }
      {
        std::ifstream f(base + "sm89_t_f32_rnd.txt");
        std::string t; int n = 0;
        if (!(f >> t >> n) || t != "f32_rnd_t" || n != 330) emu::stop("bad sm89_t_f32_rnd.txt");
        for (int i = 0; i < n; ++i) {
          uint32_t a, b, c, o[16];
          if (!(f >> std::hex >> a >> b >> c)) emu::stop("bad rnd row");
          for (int k = 0; k < 16; ++k) if (!(f >> o[k])) emu::stop("bad rnd out");
          f >> std::dec;
          const float fa = bits<float>(a), fb = bits<float>(b), fc = bits<float>(c);
          const uint32_t g[16] = {
              bits<uint32_t>(emu::ops_ada::fadd_rn(fa, fb)), bits<uint32_t>(emu::ops_ada::fadd_rz(fa, fb)),
              bits<uint32_t>(emu::ops_ada::fadd_ru(fa, fb)), bits<uint32_t>(emu::ops_ada::fadd_rd(fa, fb)),
              bits<uint32_t>(emu::ops_ada::fmul_rn(fa, fb)), bits<uint32_t>(emu::ops_ada::fmul_rz(fa, fb)),
              bits<uint32_t>(emu::ops_ada::fmul_ru(fa, fb)), bits<uint32_t>(emu::ops_ada::fmul_rd(fa, fb)),
              bits<uint32_t>(emu::ops_ada::fmaf_rn(fa, fb, fc)), bits<uint32_t>(emu::ops_ada::fmaf_rz(fa, fb, fc)),
              bits<uint32_t>(emu::ops_ada::fmaf_ru(fa, fb, fc)), bits<uint32_t>(emu::ops_ada::fmaf_rd(fa, fb, fc)),
              bits<uint32_t>(emu::ops_ada::fdiv_rn(fa, fb)), bits<uint32_t>(emu::ops_ada::fdiv_rz(fa, fb)),
              bits<uint32_t>(emu::ops_ada::fdiv_ru(fa, fb)), bits<uint32_t>(emu::ops_ada::fdiv_rd(fa, fb)),
          };
          for (int k = 0; k < 16; ++k) d_rnd[k] += (g[k] != o[k]);
        }
      }
      {
        std::ifstream f(base + "sm89_t_f64.txt");
        std::string t; int n = 0;
        if (!(f >> t >> n) || t != "f64_t" || n != 325) emu::stop("bad sm89_t_f64.txt");
        for (int i = 0; i < n; ++i) {
          uint64_t a, b, o[4];
          if (!(f >> std::hex >> a >> b >> o[0] >> o[1] >> o[2] >> o[3] >> std::dec)) emu::stop("bad f64 row");
          const double da = bits<double>(a), db = bits<double>(b);
          const uint64_t g[4] = {
              bits<uint64_t>(emu::ops_ada::dadd_rn_sm89(da, db)),
              bits<uint64_t>(emu::ops_ada::dsub_rn_sm89(da, db)),
              bits<uint64_t>(emu::ops_ada::dmul_rn_sm89(da, db)),
              bits<uint64_t>(emu::ops_ada::ddiv_rn_sm89(da, db)),
          };
          for (int k = 0; k < 4; ++k) d_f64[k] += (g[k] != o[k]);
        }
      }
      {
        std::ifstream f(base + "sm89_t_h2b2.txt");
        std::string t; int n = 0;
        if (!(f >> t >> n) || t != "h2b2_t" || n != 850) emu::stop("bad sm89_t_h2b2.txt");
        for (int i = 0; i < n; ++i) {
          uint32_t a, b, c, o[5];
          if (!(f >> std::hex >> a >> b >> c >> o[0] >> o[1] >> o[2] >> o[3] >> o[4] >> std::dec)) emu::stop("bad h2b2 row");
          if (i < n / 2) {
            const uint32_t g[5] = {emu::ops_ada::hadd2(a, b), emu::ops_ada::hmul2(a, b), emu::ops_ada::hfma2(a, b, c),
                                   emu::ops_ada::hmax2(a, b), emu::ops_ada::hmin2(a, b)};
            for (int k = 0; k < 5; ++k) d_h2[k] += (g[k] != o[k]);
            // Verify scalar hmax/hmin match both packed lanes independently
            expect(emu::ops_ada::hmax(uint16_t(a), uint16_t(b)) == uint16_t(o[3]), "scalar hmax lo");
            expect(emu::ops_ada::hmax(uint16_t(a >> 16), uint16_t(b >> 16)) == uint16_t(o[3] >> 16), "scalar hmax hi");
            expect(emu::ops_ada::hmin(uint16_t(a), uint16_t(b)) == uint16_t(o[4]), "scalar hmin lo");
            expect(emu::ops_ada::hmin(uint16_t(a >> 16), uint16_t(b >> 16)) == uint16_t(o[4] >> 16), "scalar hmin hi");
          } else {
            const uint32_t g[5] = {emu::ops_ada::bf162_add(a, b), emu::ops_ada::bf162_mul(a, b), emu::ops_ada::bf162_fma(a, b, c),
                                   emu::ops_ada::bf162_max(a, b), emu::ops_ada::bf162_min(a, b)};
            for (int k = 0; k < 5; ++k) d_b2[k] += (g[k] != o[k]);
            expect(emu::ops_ada::bf16_max(uint16_t(a), uint16_t(b)) == uint16_t(o[3]), "scalar bf16_max lo");
            expect(emu::ops_ada::bf16_max(uint16_t(a >> 16), uint16_t(b >> 16)) == uint16_t(o[3] >> 16), "scalar bf16_max hi");
            expect(emu::ops_ada::bf16_min(uint16_t(a), uint16_t(b)) == uint16_t(o[4]), "scalar bf16_min lo");
            expect(emu::ops_ada::bf16_min(uint16_t(a >> 16), uint16_t(b >> 16)) == uint16_t(o[4] >> 16), "scalar bf16_min hi");
          }
        }
      }
      {
        std::ifstream f(base + "sm89_t_sfu.txt");
        std::string t; int n = 0;
        if (!(f >> t >> n) || t != "sfu_t" || n != 43) emu::stop("bad sm89_t_sfu.txt");
        for (int i = 0; i < n; ++i) {
          uint32_t x, o[7];
          if (!(f >> std::hex >> x)) emu::stop("bad sfu row");
          for (int k = 0; k < 7; ++k) if (!(f >> o[k])) emu::stop("bad sfu out");
          f >> std::dec;
          const float fx = bits<float>(x);
          const uint32_t g[7] = {
              bits<uint32_t>(emu::ops_ada::ex2_approx_ftz(fx)),
              bits<uint32_t>(emu::ops_ada::lg2_approx_ftz(fx)),
              bits<uint32_t>(emu::ops_ada::rcp_approx_ftz(fx)),
              bits<uint32_t>(emu::ops_ada::rsqrt_approx_ftz(fx)),
              bits<uint32_t>(emu::ops_ada::sin_approx_ftz(fx)),
              bits<uint32_t>(emu::ops_ada::cos_approx_ftz(fx)),
              bits<uint32_t>(emu::ops_ada::tanh_approx(fx)),
          };
          for (int k = 0; k < 7; ++k) {
            if (is_sfu_exact_special(k, x, o[k])) {
              if (g[k] != o[k]) {
                if (d_sfu[k] == 0)
                  fprintf(stderr, "SFU_SPEC op=%d fz=%d rm=%d x=%08x got=%08x want=%08x\n", k, fz, m, x, g[k], o[k]);
                ++d_sfu[k];
              }
            } else {
              const uint32_t u = ulp_dist(g[k], o[k]);
              const double ae = std::fabs(static_cast<double>(bits<float>(g[k])) - static_cast<double>(bits<float>(o[k])));
              const uint32_t lim = (k == 0) ? 2u : (k == 1) ? 40u : (k == 2 || k == 3) ? 2u : 128u;
              const bool ok = (k == 4 || k == 5) ? (ae <= 1.0e-6) : (u <= lim);
              if (!ok) {
                if (d_sfu[k] == 0)
                  fprintf(stderr, "SFU_FIN op=%d fz=%d rm=%d x=%08x got=%08x want=%08x ulp=%u ae=%.3e\n",
                          k, fz, m, x, g[k], o[k], u, ae);
                ++d_sfu[k];
              }
            }
          }
        }
      }
    }
  }
  fesetround(saved_rm);
#ifdef OPS_ADA_HAVE_MXCSR
  _MM_SET_FLUSH_ZERO_MODE(saved_fz);
  _MM_SET_DENORMALS_ZERO_MODE(saved_dz);
#endif
  for (int k = 0; k < 4; ++k) expect(d_cvt[k] == 0, "torture cvt mismatch k=" + std::to_string(k));
  for (int k = 0; k < 16; ++k) expect(d_rnd[k] == 0, "torture f32_rnd mismatch k=" + std::to_string(k));
  for (int k = 0; k < 4; ++k) expect(d_f64[k] == 0, "torture f64 mismatch k=" + std::to_string(k));
  for (int k = 0; k < 5; ++k) expect(d_h2[k] == 0 && d_b2[k] == 0, "torture h2/b2 mismatch k=" + std::to_string(k));
  for (int k = 0; k < 7; ++k) expect(d_sfu[k] == 0, "torture sfu mismatch k=" + std::to_string(k));
  // Explicit hi-lane FP32->narrow double-round traps + f64_to_f32_rn exact tie-to-even/subnormal checks
  expect(emu::ops_ada::hfma2(0x2F100000u, 0x1C880000u, 0x3C000000u) == 0x3C010000u, "hfma2 hi fp32 double-round");
  expect(emu::ops_ada::bf162_fma(0x3E140000u, 0x40E00000u, 0xAB800000u) == 0x3F810000u, "bf162_fma hi fp32 double-round");
  expect(emu::ops_ada::detail::f64_to_f32_rn(bits<double>(0x3FF0000000000000ull + (1ull << 28))) == 0x3F800000u, "f64->f32 tie-even");
  expect(emu::ops_ada::detail::f64_to_f32_rn(bits<double>(0x3FF0000020000000ull + (1ull << 28))) == 0x3F800002u, "f64->f32 tie-odd");
  expect(emu::ops_ada::detail::f64_to_f32_rn(bits<double>(0x3690000000000000ull)) == 0x00000000u, "f64->f32 2^-150 tie-even");
  expect(emu::ops_ada::detail::f64_to_f32_rn(bits<double>(0x3690000000000001ull)) == 0x00000001u, "f64->f32 2^-150+eps");
  printf("torture envs=%dx4 cvt=[%d,%d,%d,%d] f64=[%d,%d,%d,%d] h2=[%d,%d,%d,%d,%d] b2=[%d,%d,%d,%d,%d] sfu=[%d,%d,%d,%d,%d,%d,%d]\n",
         n_fz, d_cvt[0], d_cvt[1], d_cvt[2], d_cvt[3], d_f64[0], d_f64[1], d_f64[2], d_f64[3],
         d_h2[0], d_h2[1], d_h2[2], d_h2[3], d_h2[4], d_b2[0], d_b2[1], d_b2[2], d_b2[3], d_b2[4],
         d_sfu[0], d_sfu[1], d_sfu[2], d_sfu[3], d_sfu[4], d_sfu[5], d_sfu[6]);
  return failures ? 1 : 0;
}
