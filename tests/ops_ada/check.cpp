// Layer 2 Ada Lovelace (sm_89, RTX 4060 Ti, CUDA 13.5) checks against real silicon captures:
//   cvt_f16   all 65,536 f16x2->e4m3x2/e5m2x2 + all 256 fp8x2->{f16x2,bf16x2} + lo!=hi byte order
//   cvt_f32   f32->{e4m3x2,e5m2x2,f16x2,bf16x2} NaN/tie/subnormal/sat across 4 host rounding modes
//   f32_rnd   {add,mul,fma,div}_{rn,rz,ru,rd} bit-exact vs sm_89 + 4 host rounding modes + traps
//   f64_rn    scoped sm_89 binary64 NaN payload/sign/indet/Inf/subnormal profile (defaults intact)
//   h2_bf2    half2/bf162 {add,mul,fma,max,min} bit-exact vs sm_89 + single-round/overflow-cancel
//   sfu       MUFU {ex2,lg2,rcp,rsqrt,sin,cos,tanh} exact specials + measured ULP/abs error bounds
#include "api.h"
#include "ops_ada.h"

#include <cmath>
#include <fenv.h>
#include <fstream>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <vector>

namespace {
using emu::bits;
int failures = 0;

void expect(bool ok, const std::string& what) {
  if (!ok) fprintf(stderr, "ops_ada: %s\n", what.c_str()), ++failures;
}

static const int kHostModes[4] = {FE_TONEAREST, FE_TOWARDZERO, FE_UPWARD, FE_DOWNWARD};

void cvt_f16(const char* f16_to_fp8_path, const char* fp8_to_f16_path) {
  std::ifstream f1(f16_to_fp8_path);
  if (!f1) emu::stop("cannot open sm89_f16_to_fp8.txt");
  std::string tag; size_t n = 0;
  size_t d_e4 = 0, d_e5 = 0;
  auto read_hex_bytes = [&](const char* want_tag, std::vector<uint8_t>& out) {
    if (!(f1 >> tag >> n) || tag != want_tag || n != 65536) emu::stop("bad f16_to_fp8 header");
    out.resize(n);
    std::string line;
    size_t idx = 0;
    while (idx < n && (f1 >> line)) {
      if (line.size() != 128) emu::stop("bad f16_to_fp8 row");
      for (size_t j = 0; j < 64; ++j)
        out[idx++] = static_cast<uint8_t>(std::stoul(line.substr(j * 2, 2), nullptr, 16));
    }
    if (idx != n) emu::stop("short f16_to_fp8 table");
  };
  std::vector<uint8_t> want_e4, want_e5;
  read_hex_bytes("f16_to_e4m3", want_e4);
  read_hex_bytes("f16_to_e5m2", want_e5);
  for (uint32_t i = 0; i < 65536u; ++i) {
    const uint32_t h2 = i | (i << 16);
    const uint16_t ge4 = emu::ops_ada::cvt_e4m3x2_rn_satfinite_f16x2(h2);
    const uint16_t ge5 = emu::ops_ada::cvt_e5m2x2_rn_satfinite_f16x2(h2);
    d_e4 += (ge4 != uint16_t(want_e4[i] | (uint16_t(want_e4[i]) << 8)));
    d_e5 += (ge5 != uint16_t(want_e5[i] | (uint16_t(want_e5[i]) << 8)));
  }
  // Distinct lo != hi byte-order checks verified on sm_89 (probe_layer2_traps.cu)
  expect(emu::ops_ada::cvt_e4m3x2_rn_satfinite_f16x2(0x40003C00u) == 0x4038u, "f16x2->e4m3x2 lo!=hi");
  expect(emu::ops_ada::cvt_e5m2x2_rn_satfinite_f16x2(0x40003C00u) == 0x403Cu, "f16x2->e5m2x2 lo!=hi");

  std::ifstream f2(fp8_to_f16_path);
  if (!f2) emu::stop("cannot open sm89_fp8_to_f16.txt");
  auto read_u16s = [&](const char* want_tag, std::vector<uint16_t>& out) {
    if (!(f2 >> tag >> n) || tag != want_tag || n != 256) emu::stop("bad fp8_to_f16 header");
    out.resize(n);
    for (size_t i = 0; i < n; ++i) {
      unsigned v = 0;
      if (!(f2 >> std::hex >> v >> std::dec)) emu::stop("bad fp8_to_f16 value");
      out[i] = static_cast<uint16_t>(v);
    }
  };
  std::vector<uint16_t> wf4, wf5;
  read_u16s("e4m3_to_f16", wf4);
  read_u16s("e5m2_to_f16", wf5);
  size_t d_f4 = 0, d_f5 = 0, d_b4 = 0, d_b5 = 0;
  for (uint32_t i = 0; i < 256u; ++i) {
    const uint16_t p = static_cast<uint16_t>(i | (i << 8));
    const uint32_t gf4 = emu::ops_ada::e4m3x2_to_f16x2(p);
    const uint32_t gf5 = emu::ops_ada::e5m2x2_to_f16x2(p);
    d_f4 += (gf4 != (uint32_t(wf4[i]) | (uint32_t(wf4[i]) << 16)));
    d_f5 += (gf5 != (uint32_t(wf5[i]) | (uint32_t(wf5[i]) << 16)));
    // Independent exact reference for FP8 -> BF16 (ptxas 13.5 rejects direct PTX on sm_89; exact via FP32)
    auto ref_bf16 = [](uint16_t h) -> uint16_t {
      if ((h & 0x7C00u) == 0x7C00u && (h & 0x03FFu) != 0u) return 0x7FFFu;
      const float fv = emu::float_of_half(h);
      const uint32_t u = bits<uint32_t>(fv);
      if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FFFu;
      if ((u & 0x7F800000u) == 0x7F800000u) return static_cast<uint16_t>((u >> 16) & 0xFFFFu);
      const uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
      return static_cast<uint16_t>(r >> 16);
    };
    const uint16_t wb4 = ref_bf16(wf4[i]), wb5 = ref_bf16(wf5[i]);
    d_b4 += (emu::ops_ada::e4m3x2_to_bf16x2(p) != (uint32_t(wb4) | (uint32_t(wb4) << 16)));
    d_b5 += (emu::ops_ada::e5m2x2_to_bf16x2(p) != (uint32_t(wb5) | (uint32_t(wb5) << 16)));
  }
  expect(emu::ops_ada::e4m3x2_to_f16x2(0x4038u) == 0x40003C00u, "e4m3x2->f16x2 lo!=hi");
  expect(emu::ops_ada::e5m2x2_to_f16x2(0x403Cu) == 0x40003C00u, "e5m2x2->f16x2 lo!=hi");
  expect(emu::ops_ada::e4m3x2_to_bf16x2(0x4038u) == 0x40003F80u, "e4m3x2->bf16x2 lo!=hi");
  expect(emu::ops_ada::e5m2x2_to_bf16x2(0x403Cu) == 0x40003F80u, "e5m2x2->bf16x2 lo!=hi");
  expect(emu::ops_ada::e4m3x2_to_bf16x2(0xFF7Fu) == 0x7FFF7FFFu, "e4m3x2->bf16x2 NaN");
  expect(emu::ops_ada::e5m2x2_to_bf16x2(0xFD7Du) == 0x7FFF7FFFu, "e5m2x2->bf16x2 NaN");
  printf("cvt_f16 e4=%zu/65536 e5=%zu/65536 | fp8->f16 e4=%zu/256 e5=%zu/256 | fp8->bf16 e4=%zu/256 e5=%zu/256\n",
         d_e4, d_e5, d_f4, d_f5, d_b4, d_b5);
  expect(d_e4 == 0 && d_e5 == 0 && d_f4 == 0 && d_f5 == 0 && d_b4 == 0 && d_b5 == 0, "cvt_f16 mismatch vs sm_89");
}

void cvt_f32(const char* path) {
  std::ifstream f(path);
  if (!f) emu::stop("cannot open sm89_f32_cvt.txt");
  std::string tag; size_t n = 0;
  if (!(f >> tag >> n) || tag != "f32_cvt") emu::stop("bad f32_cvt header");
  struct Row { uint32_t a, b, f16, bf16; uint16_t e4, e5; };
  std::vector<Row> rows(n);
  for (size_t i = 0; i < n; ++i) {
    unsigned e4 = 0, e5 = 0;
    if (!(f >> std::hex >> rows[i].a >> rows[i].b >> e4 >> e5 >> rows[i].f16 >> rows[i].bf16 >> std::dec))
      emu::stop("bad f32_cvt row");
    rows[i].e4 = static_cast<uint16_t>(e4);
    rows[i].e5 = static_cast<uint16_t>(e5);
  }
  const int saved = fegetround();
  size_t de4 = 0, de5 = 0, df16 = 0, dbf16 = 0;
  for (int m : kHostModes) {
    fesetround(m);
    for (const Row& r : rows) {
      const float hi = bits<float>(r.a), lo = bits<float>(r.b);
      de4 += (emu::ops_ada::cvt_e4m3x2_rn_satfinite(hi, lo) != r.e4);
      de5 += (emu::ops_ada::cvt_e5m2x2_rn_satfinite(hi, lo) != r.e5);
      df16 += (emu::ops_ada::cvt_rn_f16x2_f32(hi, lo) != r.f16);
      dbf16 += (emu::ops_ada::cvt_rn_bf16x2_f32(hi, lo) != r.bf16);
    }
  }
  fesetround(saved);
  // Explicit bf16 normal/subnormal ties (verified at runtime on sm_89) + NaN checks
  expect(emu::ops_ada::cvt_rn_bf16x2_f32(bits<float>(0x3F818000u), bits<float>(0x3F808000u)) == 0x3F823F80u, "bf16 tie-odd/even");
  expect(emu::ops_ada::cvt_rn_bf16x2_f32(bits<float>(0x00018000u), bits<float>(0x00008000u)) == 0x00020000u, "bf16 subnorm tie 0/1");
  expect(emu::ops_ada::cvt_rn_bf16x2_f32(bits<float>(0x00038000u), bits<float>(0x00028000u)) == 0x00040002u, "bf16 subnorm tie 2/3");
  expect(emu::ops_ada::cvt_rn_bf16x2_f32(bits<float>(0x007F8000u), bits<float>(0x007E8000u)) == 0x0080007Eu, "bf16 subnorm carry");
  expect(emu::ops_ada::cvt_rn_bf16x2_f32(bits<float>(0x80018000u), bits<float>(0x80008000u)) == 0x80028000u, "bf16 neg subnorm tie 0/1");
  expect(emu::ops_ada::cvt_rn_bf16x2_f32(bits<float>(0x80038000u), bits<float>(0x80028000u)) == 0x80048002u, "bf16 neg subnorm tie 2/3");
  expect(emu::ops_ada::cvt_rn_bf16x2_f32(bits<float>(0x00C00000u), bits<float>(0x00400000u)) == 0x00C00040u, "bf16 subnorm exact");
  expect(emu::ops_ada::cvt_e4m3x2_rn_satfinite(bits<float>(0x43E80000u), bits<float>(0x43F00000u)) == 0x7E7Eu, "e4m3 sat 464/480");
  expect(emu::ops_ada::cvt_e4m3x2_rn_satfinite(bits<float>(0xC3E80001u), bits<float>(0x43E80001u)) == 0xFE7Eu, "e4m3 sat +-(464+1ulp)");
  expect(emu::ops_ada::cvt_e4m3x2_rn_satfinite(bits<float>(0xFFC01234u), bits<float>(0x7F800001u)) == 0x7F7Fu, "e4m3 NaN 0x7F");
  expect(emu::ops_ada::cvt_e5m2x2_rn_satfinite(bits<float>(0xFFC01234u), bits<float>(0x7F800001u)) == 0x7F7Fu, "e5m2 NaN 0x7F");
  printf("cvt_f32 n=%zu x 4modes: e4=%zu e5=%zu f16=%zu bf16=%zu\n", n, de4, de5, df16, dbf16);
  expect(de4 == 0 && de5 == 0 && df16 == 0 && dbf16 == 0, "cvt_f32 mismatch vs sm_89");
}

void f32_rnd(const char* path) {
  std::ifstream f(path);
  if (!f) emu::stop("cannot open sm89_f32_rnd.txt");
  std::string tag; size_t n = 0;
  if (!(f >> tag >> n) || tag != "f32_rnd") emu::stop("bad f32_rnd header");
  struct Row { uint32_t a, b, c, o[16]; };
  std::vector<Row> rows(n);
  for (size_t i = 0; i < n; ++i) {
    if (!(f >> std::hex >> rows[i].a >> rows[i].b >> rows[i].c)) emu::stop("bad f32_rnd hdr");
    for (int k = 0; k < 16; ++k) if (!(f >> rows[i].o[k])) emu::stop("bad f32_rnd out");
    f >> std::dec;
  }
  const int saved = fegetround();
  size_t diffs[16] = {};
  for (int m : kHostModes) {
    fesetround(m);
    for (const Row& r : rows) {
      const float fa = bits<float>(r.a), fb = bits<float>(r.b), fc = bits<float>(r.c);
      const uint32_t got[16] = {
          bits<uint32_t>(emu::ops_ada::fadd_rn(fa, fb)),
          bits<uint32_t>(emu::ops_ada::fadd_rz(fa, fb)),
          bits<uint32_t>(emu::ops_ada::fadd_ru(fa, fb)),
          bits<uint32_t>(emu::ops_ada::fadd_rd(fa, fb)),
          bits<uint32_t>(emu::ops_ada::fmul_rn(fa, fb)),
          bits<uint32_t>(emu::ops_ada::fmul_rz(fa, fb)),
          bits<uint32_t>(emu::ops_ada::fmul_ru(fa, fb)),
          bits<uint32_t>(emu::ops_ada::fmul_rd(fa, fb)),
          bits<uint32_t>(emu::ops_ada::fmaf_rn(fa, fb, fc)),
          bits<uint32_t>(emu::ops_ada::fmaf_rz(fa, fb, fc)),
          bits<uint32_t>(emu::ops_ada::fmaf_ru(fa, fb, fc)),
          bits<uint32_t>(emu::ops_ada::fmaf_rd(fa, fb, fc)),
          bits<uint32_t>(emu::ops_ada::fdiv_rn(fa, fb)),
          bits<uint32_t>(emu::ops_ada::fdiv_rz(fa, fb)),
          bits<uint32_t>(emu::ops_ada::fdiv_ru(fa, fb)),
          bits<uint32_t>(emu::ops_ada::fdiv_rd(fa, fb)),
      };
      for (int k = 0; k < 16; ++k) {
        if (got[k] != r.o[k]) {
          if (diffs[k] == 0)
            fprintf(stderr, "f32_rnd op=%d host=%d a=%08x b=%08x c=%08x got=%08x want=%08x\n", k, m, r.a, r.b, r.c, got[k], r.o[k]);
          ++diffs[k];
        }
      }
    }
  }
  fesetround(saved);
  // Explicit signed-zero, overflow, and FP64 double-round trap checks
  expect(bits<uint32_t>(emu::ops_ada::fadd_rd(0.0f, -0.0f)) == 0x80000000u, "fadd_rd (+0)+(-0)=-0");
  expect(bits<uint32_t>(emu::ops_ada::fadd_rd(0.0f, 0.0f)) == 0x00000000u, "fadd_rd (+0)+(+0)=+0");
  expect(bits<uint32_t>(emu::ops_ada::fmaf_rz(bits<float>(0x3F800001u), bits<float>(0x3F800001u), bits<float>(0xBF800002u))) == 0x28800000u, "fmaf_rz cancel");
  expect(bits<uint32_t>(emu::ops_ada::fmaf_rd(bits<float>(0xBF800001u), bits<float>(0x3F800001u), bits<float>(0x3F800002u))) == 0xA8800000u, "fmaf_rd cancel");
  expect(bits<uint32_t>(emu::ops_ada::fdiv_rz(1.0f, 3.0f)) == 0x3EAAAAABu - 1u, "fdiv_rz 1/3");
  expect(bits<uint32_t>(emu::ops_ada::fdiv_ru(1.0f, 3.0f)) == 0x3EAAAAABu, "fdiv_ru 1/3");
  expect(bits<uint32_t>(emu::ops_ada::fdiv_rd(-1.0f, 3.0f)) == 0xBEAAAAABu, "fdiv_rd -1/3");
  expect(bits<uint32_t>(emu::ops_ada::fdiv_ru(-1.0f, 3.0f)) == 0xBEAAAAABu - 1u, "fdiv_ru -1/3");
  // Exact 1.0 + 2^-23 * 2^-29 = FP64 round-to-odd trap (positive & negative)
  expect(bits<uint32_t>(emu::ops_ada::fmaf_ru(bits<float>(0x33800000u), bits<float>(0x31000000u), 1.0f)) == 0x3F800001u, "fmaf_ru tiny>0");
  expect(bits<uint32_t>(emu::ops_ada::fmaf_rz(bits<float>(0x33800000u), bits<float>(0x31000000u), 1.0f)) == 0x3F800000u, "fmaf_rz tiny>0");
  expect(bits<uint32_t>(emu::ops_ada::fmaf_rd(bits<float>(0xB3800000u), bits<float>(0x31000000u), -1.0f)) == 0xBF800001u, "fmaf_rd tiny<0");
  size_t total = 0;
  for (size_t d : diffs) total += d;
  printf("f32_rnd n=%zu x 16ops x 4modes: total_diff=%zu\n", n, total);
  expect(total == 0, "f32_rnd mismatch vs sm_89");
}

void f64_rn(const char* path) {
  std::ifstream f(path);
  if (!f) emu::stop("cannot open sm89_f64_rn.txt");
  std::string tag; size_t n = 0;
  if (!(f >> tag >> n) || tag != "f64_rn") emu::stop("bad f64_rn header");
  struct Row { uint64_t a, b, o[4]; };
  std::vector<Row> rows(n);
  for (size_t i = 0; i < n; ++i) {
    if (!(f >> std::hex >> rows[i].a >> rows[i].b >> rows[i].o[0] >> rows[i].o[1] >> rows[i].o[2] >> rows[i].o[3] >> std::dec))
      emu::stop("bad f64_rn row");
  }
  const int saved = fegetround();
  size_t diffs[4] = {};
  for (int m : kHostModes) {
    fesetround(m);
    for (const Row& r : rows) {
      const double da = bits<double>(r.a), db = bits<double>(r.b);
      const uint64_t got[4] = {
          bits<uint64_t>(emu::ops_ada::dadd_rn_sm89(da, db)),
          bits<uint64_t>(emu::ops_ada::dsub_rn_sm89(da, db)),
          bits<uint64_t>(emu::ops_ada::dmul_rn_sm89(da, db)),
          bits<uint64_t>(emu::ops_ada::ddiv_rn_sm89(da, db)),
      };
      for (int k = 0; k < 4; ++k) {
        if (got[k] != r.o[k]) {
          if (diffs[k] == 0)
            fprintf(stderr, "f64_rn op=%d host=%d a=%016llx b=%016llx got=%016llx want=%016llx\n",
                    k, m, (unsigned long long)r.a, (unsigned long long)r.b,
                    (unsigned long long)got[k], (unsigned long long)r.o[k]);
          ++diffs[k];
        }
      }
    }
  }
  fesetround(saved);
  // Sticky-bit tie-break trap captured on sm_89: q = 0x40000000000002, rem = 2
  expect(bits<uint64_t>(emu::ops_ada::ddiv_rn_sm89(bits<double>(0x3FF0000000000000ull), bits<double>(0x3FFFFFFFFFFFFFFFull))) == 0x3FE0000000000001ull, "ddiv_rn_sm89 sticky 1/(2-2^-52)");
  expect(bits<uint64_t>(emu::ops_ada::ddiv_rn_sm89(bits<double>(0x3FF0000000000001ull), bits<double>(0x3FFFFFFFFFFFFFFFull))) == 0x3FE0000000000002ull, "ddiv_rn_sm89 1+eps/(2-2^-52)");
  size_t total = diffs[0] + diffs[1] + diffs[2] + diffs[3];
  printf("f64_rn n=%zu x 4ops x 4modes: diffs=[%zu,%zu,%zu,%zu]\n", n, diffs[0], diffs[1], diffs[2], diffs[3]);
  expect(total == 0, "f64_rn_sm89 mismatch vs sm_89");
}

void h2_bf2(const char* path) {
  std::ifstream f(path);
  if (!f) emu::stop("cannot open sm89_h2_bf2.txt");
  std::string tag; size_t n = 0;
  if (!(f >> tag >> n) || tag != "h2_bf2" || n != 1152) emu::stop("bad h2_bf2 header");
  size_t dh[5] = {}, db[5] = {};
  for (size_t i = 0; i < n; ++i) {
    uint32_t a, b, c, o[5];
    if (!(f >> std::hex >> a >> b >> c >> o[0] >> o[1] >> o[2] >> o[3] >> o[4] >> std::dec))
      emu::stop("bad h2_bf2 row");
    if (i < 576) {
      const uint32_t g[5] = {
          emu::ops_ada::hadd2(a, b), emu::ops_ada::hmul2(a, b), emu::ops_ada::hfma2(a, b, c),
          emu::ops_ada::hmax2(a, b), emu::ops_ada::hmin2(a, b)};
      for (int k = 0; k < 5; ++k) if (g[k] != o[k]) {
        if (dh[k] == 0) fprintf(stderr, "half2 op=%d a=%08x b=%08x c=%08x got=%08x want=%08x\n", k, a, b, c, g[k], o[k]);
        ++dh[k];
      }
    } else {
      const uint32_t g[5] = {
          emu::ops_ada::bf162_add(a, b), emu::ops_ada::bf162_mul(a, b), emu::ops_ada::bf162_fma(a, b, c),
          emu::ops_ada::bf162_max(a, b), emu::ops_ada::bf162_min(a, b)};
      for (int k = 0; k < 5; ++k) if (g[k] != o[k]) {
        if (db[k] == 0) fprintf(stderr, "bf162 op=%d a=%08x b=%08x c=%08x got=%08x want=%08x\n", k, a, b, c, g[k], o[k]);
        ++db[k];
      }
    }
  }
  // Single-rounding, overflow-cancellation, subnormal tie, and scalar hmax/hmin checks (probe_layer2_traps.cu)
  expect(emu::ops_ada::hfma2(0x3C01u, 0x3C01u, 0xBC02u) == 0x00000010u, "hfma2 single-round 2^-20");
  expect(emu::ops_ada::hfma2(0x7BFFu, 0x4000u, 0xFBFFu) == 0x00007BFFu, "hfma2 ovf-cancel 65504");
  expect(emu::ops_ada::hfma2(0x0400u, 0x1000u, 0x0001u) == 0x00000002u, "hfma2 subnorm tie-odd");
  expect(emu::ops_ada::hfma2(0x0400u, 0x1000u, 0x0000u) == 0x00000000u, "hfma2 subnorm tie-even");
  expect(emu::ops_ada::bf162_fma(0x3F81u, 0x3F81u, 0xBF82u) == 0x00003880u, "bf162_fma single-round 2^-14");
  expect(emu::ops_ada::bf162_fma(0x7F7Fu, 0x4000u, 0xFF7Fu) == 0x00007F7Fu, "bf162_fma ovf-cancel bmax");
  expect(emu::ops_ada::bf162_fma(0x0080u, 0x3F00u, 0x0001u) == 0x00000041u, "bf162_fma subnorm 2^-127+2^-133");
  expect(emu::ops_ada::bf162_fma(0x0001u, 0x3F00u, 0x0001u) == 0x00000002u, "bf162_fma subnorm tie");
  // True FP32->narrow double-rounding traps captured on sm_89 (FP32 RN would give 0x3C00 and 0x3F82)
  expect(emu::ops_ada::hfma2(0x2F10u, 0x1C88u, 0x3C00u) == 0x00003C01u, "hfma2 fp32 double-round trap");
  expect(emu::ops_ada::bf162_fma(0x3E14u, 0x40E0u, 0xAB80u) == 0x00003F81u, "bf162_fma fp32 double-round trap");
  expect(emu::ops_ada::hmax(0x7C01u, 0x3C00u) == 0x3C00u, "hmax one NaN");
  expect(emu::ops_ada::hmin(0x7C01u, 0x3C00u) == 0x3C00u, "hmin one NaN");
  expect(emu::ops_ada::bf16_max(0x7F81u, 0x3F80u) == 0x3F80u, "bf16_max one NaN");
  expect(emu::ops_ada::bf16_min(0x7F81u, 0x3F80u) == 0x3F80u, "bf16_min one NaN");
  printf("h2_bf2 half2=[%zu,%zu,%zu,%zu,%zu] bf162=[%zu,%zu,%zu,%zu,%zu]\n",
         dh[0], dh[1], dh[2], dh[3], dh[4], db[0], db[1], db[2], db[3], db[4]);
  for (int k = 0; k < 5; ++k) expect(dh[k] == 0 && db[k] == 0, "h2_bf2 mismatch vs sm_89");
}

uint32_t ulp_dist(uint32_t a, uint32_t b) {
  auto ord = [](uint32_t u) -> int64_t {
    return (u & 0x80000000u) ? -static_cast<int64_t>(u & 0x7FFFFFFFu) : static_cast<int64_t>(u);
  };
  const int64_t d = ord(a) - ord(b);
  return static_cast<uint32_t>(d < 0 ? -d : d);
}

void sfu(const char* path) {
  std::ifstream f(path);
  if (!f) emu::stop("cannot open sm89_sfu.txt");
  std::string tag; size_t n = 0;
  if (!(f >> tag >> n) || tag != "sfu" || n < 32) emu::stop("bad sfu header");
  size_t spec_diff[7] = {};
  uint32_t max_ulp[7] = {};
  double max_abs[7] = {};
  // Measured sm_89 MUFU bounds (from sm89_sfu.txt grid, matching runtime FMUL.RZ 1/(2*pi))
  static const uint32_t kMaxUlp[7] = {2u, 40u, 1u, 1u, 0xFFFFFFFFu, 0xFFFFFFFFu, 128u};
  static const double kMaxAbs[7] = {1e-5, 2.5e-6, 1e-5, 1e-5, 1.0e-6, 1.0e-6, 1.0e-5};
  for (size_t i = 0; i < n; ++i) {
    uint32_t x, o[7];
    if (!(f >> std::hex >> x >> o[0] >> o[1] >> o[2] >> o[3] >> o[4] >> o[5] >> o[6] >> std::dec))
      emu::stop("bad sfu row");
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
    if (i < 31) {
      // Exact special-value bit table against sm_89 (subnormals, FTZ, +/-0, +/-Inf, NaN, domain errors)
      for (int k = 0; k < 7; ++k) {
        if ((k == 1 || k == 3 || k == 4 || k == 5 || k == 6) && i >= 8 && i < 24) {
          // Finite non-special points checked by ULP/abs error vs captured sm_89 word
          const uint32_t u = ulp_dist(g[k], o[k]);
          const double ae = std::fabs(static_cast<double>(bits<float>(g[k])) - static_cast<double>(bits<float>(o[k])));
          if ((o[k] & 0x7FFFFFFFu) >= 0x7F800000u) spec_diff[k] += (g[k] != o[k]);
          else if (u > max_ulp[k]) max_ulp[k] = u;
          if (ae > max_abs[k] && (o[k] & 0x7FFFFFFFu) < 0x7F800000u) max_abs[k] = ae;
        } else if (g[k] != o[k]) {
          // Allow <= kMaxUlp on finite points in rows 6..23 and lg2(FLT_MAX) row 24; require bit-exact on all specials
          if (((i >= 6 && i <= 23) || (i == 24 && k == 1)) && (o[k] & 0x7FFFFFFFu) < 0x7F800000u &&
              ulp_dist(g[k], o[k]) <= kMaxUlp[k]) continue;
          if (spec_diff[k] == 0)
            fprintf(stderr, "sfu spec op=%d row=%zu x=%08x got=%08x want=%08x\n", k, i, x, g[k], o[k]);
          ++spec_diff[k];
        }
      }
    } else {
      for (int k = 0; k < 7; ++k) {
        const uint32_t ao = o[k] & 0x7FFFFFFFu, ag = g[k] & 0x7FFFFFFFu;
        if (ao >= 0x7F800000u || ag >= 0x7F800000u) {
          if (g[k] != o[k]) {
            if (spec_diff[k] == 0) fprintf(stderr, "sfu inf/nan op=%d x=%08x got=%08x want=%08x\n", k, x, g[k], o[k]);
            ++spec_diff[k];
          }
          continue;
        }
        const uint32_t u = ulp_dist(g[k], o[k]);
        const double ae = std::fabs(static_cast<double>(bits<float>(g[k])) - static_cast<double>(bits<float>(o[k])));
        if (u > max_ulp[k]) max_ulp[k] = u;
        if (k == 0 && std::fabs(static_cast<double>(bits<float>(o[k]))) > 1.0) continue;
        if (ae > max_abs[k]) max_abs[k] = ae;
      }
    }
  }
  printf("sfu spec_diff=[%zu,%zu,%zu,%zu,%zu,%zu,%zu] max_ulp=[%u,%u,%u,%u,%u,%u,%u] max_abs=[%.2e,%.2e,%.2e,%.2e,%.2e,%.2e,%.2e]\n",
         spec_diff[0], spec_diff[1], spec_diff[2], spec_diff[3], spec_diff[4], spec_diff[5], spec_diff[6],
         max_ulp[0], max_ulp[1], max_ulp[2], max_ulp[3], max_ulp[4], max_ulp[5], max_ulp[6],
         max_abs[0], max_abs[1], max_abs[2], max_abs[3], max_abs[4], max_abs[5], max_abs[6]);
  for (int k = 0; k < 7; ++k) {
    expect(spec_diff[k] == 0, "sfu special mismatch op=" + std::to_string(k));
    expect(max_ulp[k] <= kMaxUlp[k], "sfu ULP bound exceeded op=" + std::to_string(k));
    expect(k == 2 || k == 3 || max_abs[k] <= kMaxAbs[k], "sfu abs bound exceeded op=" + std::to_string(k));
  }
  // Check rcp/rsqrt and runtime (non-constant-folded) sin/cos FMUL.RZ 0x3e22f983 captures on sm_89
  expect(ulp_dist(bits<uint32_t>(emu::ops_ada::rcp_approx_ftz(3.0f)), 0x3EAAAAABu) <= 1u, "rcp(3)");
  expect(ulp_dist(bits<uint32_t>(emu::ops_ada::rsqrt_approx_ftz(3.0f)), 0x3F13CD3Au) <= 1u, "rsqrt(3)");
  expect(std::fabs(double(emu::ops_ada::sin_approx_ftz(bits<float>(0x49742400u))) - double(bits<float>(0xBEF15AE7u))) <= 1e-6, "sin(1e6) FMUL.RZ");
  expect(std::fabs(double(emu::ops_ada::cos_approx_ftz(bits<float>(0x49742400u))) - double(bits<float>(0x3F61C596u))) <= 1e-6, "cos(1e6) FMUL.RZ");
  expect(std::fabs(double(emu::ops_ada::sin_approx_ftz(bits<float>(0xC9742400u))) - double(bits<float>(0x3EF15AE7u))) <= 1e-6, "sin(-1e6) FMUL.RZ");
  expect(std::fabs(double(emu::ops_ada::cos_approx_ftz(bits<float>(0xC9742400u))) - double(bits<float>(0x3F61C596u))) <= 1e-6, "cos(-1e6) FMUL.RZ");
  expect(bits<uint32_t>(emu::ops_ada::sin_approx_ftz(bits<float>(0x4E6E6B28u))) == 0x00000000u, "sin(1e9) FMUL.RZ");
  expect(bits<uint32_t>(emu::ops_ada::cos_approx_ftz(bits<float>(0x4E6E6B28u))) == 0x3F800000u, "cos(1e9) FMUL.RZ");
  expect(bits<uint32_t>(emu::ops_ada::sin_approx_ftz(bits<float>(0xCE6E6B28u))) == 0x80000000u, "sin(-1e9) FMUL.RZ");
  expect(bits<uint32_t>(emu::ops_ada::cos_approx_ftz(bits<float>(0xCE6E6B28u))) == 0x3F800000u, "cos(-1e9) FMUL.RZ");
  expect(std::fabs(double(emu::ops_ada::sin_approx_ftz(bits<float>(0x4B490FDBu))) - double(bits<float>(0xBF3504F3u))) <= 1e-6, "sin(2^23*pi/2) FMUL.RZ");
  expect(std::fabs(double(emu::ops_ada::cos_approx_ftz(bits<float>(0x4B490FDBu))) - double(bits<float>(0x3F3504F2u))) <= 1e-6, "cos(2^23*pi/2) FMUL.RZ");
  expect(bits<uint32_t>(emu::ops_ada::sin_approx_ftz(bits<float>(0xFF7FFFFFu))) == 0x80000000u, "sin(-FLT_MAX)");
  expect(bits<uint32_t>(emu::ops_ada::sin_approx_ftz(bits<float>(0x7F7FFFFFu))) == 0x00000000u, "sin(+FLT_MAX)");
  expect(bits<uint32_t>(emu::ops_ada::cos_approx_ftz(bits<float>(0xFF7FFFFFu))) == 0x3F800000u, "cos(-FLT_MAX)");
  expect(ulp_dist(bits<uint32_t>(emu::ops_ada::lg2_approx_ftz(bits<float>(0x7F7FFFFFu))), 0x42FFFFFFu) <= 1u, "lg2(FLT_MAX)");
}
}  // namespace

int main(int argc, char** argv) {
  emu::require_build();
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "cvt_f16" && argc == 4) cvt_f16(argv[2], argv[3]);
  else if (mode == "cvt_f32" && argc == 3) cvt_f32(argv[2]);
  else if (mode == "f32_rnd" && argc == 3) f32_rnd(argv[2]);
  else if (mode == "f64_rn" && argc == 3) f64_rn(argv[2]);
  else if (mode == "h2_bf2" && argc == 3) h2_bf2(argv[2]);
  else if (mode == "sfu" && argc == 3) sfu(argv[2]);
  else return fprintf(stderr, "usage: ops_ada cvt_f16 f16.txt fp8.txt | cvt_f32|f32_rnd|f64_rn|h2_bf2|sfu file\n"), 2;
  return failures ? 1 : 0;
}
