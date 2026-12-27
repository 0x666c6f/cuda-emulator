/* fsub_rn_oracle.cpp: Standalone verification and red-falsifier suite for `emu::sub_rn` / `__fsub_rn`
 * (`sub.rn.f32`) in the Sparkplug CUDA Functional Emulator.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include "fsub_rn.h"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "cuda_emu.h"

namespace {

void require(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "fsub_rn_oracle FAIL: %s\n", msg);
    std::exit(1);
  }
}

uint32_t u32_of(float x) { return emu::bits<uint32_t>(x); }
float f32_of(uint32_t u) { return emu::bits<float>(u); }

/* Independent FP64 exact-difference reference (proven double-rounding-free for binary32 subtraction
 * because 53 significand bits exceed the maximum 25-bit midpoint + 24-bit operand interaction span).
 * Must be called under FE_TONEAREST. */
__attribute__((noinline)) uint32_t ref_fp64_sub_rn(uint32_t ua, uint32_t ub) {
  const uint32_t aa = ua & 0x7FFFFFFFu;
  const uint32_t ab = ub & 0x7FFFFFFFu;
  if (aa > 0x7F800000u || ab > 0x7F800000u) return emu::kNan;
  if (aa == 0x7F800000u && ab == 0x7F800000u && ((ua ^ ub) >> 31) == 0u) return emu::kNan;
  volatile double da = (double)f32_of(ua);
  volatile double db = (double)f32_of(ub);
  volatile float diff = (float)(da - db);
  return u32_of(emu::result(diff));
}

/* ---- Planted Mutants / Red Falsifiers --------------------------------------------------------- */

/* F1: Broken cancellation zero sign (returns -0.0f on equal finite x - x). */
uint32_t mutant_f1_neg_zero_cancel(uint32_t ua, uint32_t ub) {
  if (ua == ub && (ua & 0x7FFFFFFFu) < 0x7F800000u && (ua & 0x7FFFFFFFu) != 0u) return 0x80000000u;
  return u32_of(__fsub_rn(f32_of(ua), f32_of(ub)));
}

/* F2: Subnormal flush-to-zero (FTZ) on inputs and outputs. */
uint32_t mutant_f2_ftz(uint32_t ua, uint32_t ub) {
  if ((ua & 0x7F800000u) == 0u) ua &= 0x80000000u;
  if ((ub & 0x7F800000u) == 0u) ub &= 0x80000000u;
  uint32_t out = u32_of(__fsub_rn(f32_of(ua), f32_of(ub)));
  if ((out & 0x7F800000u) == 0u) out &= 0x80000000u;
  return out;
}

/* F3: Round-toward-zero (RTZ) instead of round-to-nearest-even (RNE). */
uint32_t mutant_f3_rtz(uint32_t ua, uint32_t ub) {
  const uint32_t aa = ua & 0x7FFFFFFFu, ab = ub & 0x7FFFFFFFu;
  if (aa >= 0x7F800000u || ab >= 0x7F800000u) return u32_of(__fsub_rn(f32_of(ua), f32_of(ub)));
  const int saved = std::fegetround();
  std::fesetround(FE_TOWARDZERO);
  volatile double da = (double)f32_of(ua);
  volatile double db = (double)f32_of(ub);
  volatile float r = (float)(da - db);
  std::fesetround(saved);
  return u32_of(emu::result(r));
}

/* F5: 2-bit Guard+Sticky (`<< 2`) alignment mutant (missing Round bit): when cancellation borrows
 * across a binade boundary at `1.0f - (1.5*2^-24 - 2^-47)`, Sticky shifts into Guard and creates
 * a false tie to even (`0x3F7FFFFEu` instead of `0x3F7FFFFFu`). */
uint32_t mutant_f5_2bit_gs(uint32_t ua, uint32_t ub) {
  ub ^= 0x80000000u;
  uint32_t aa = ua & 0x7FFFFFFFu, ab = ub & 0x7FFFFFFFu;
  if (aa >= 0x7F800000u || ab >= 0x7F800000u || aa == 0u || ab == 0u || (aa == ab && ((ua ^ ub) >> 31))) {
    return u32_of(__fsub_rn(f32_of(ua), f32_of(ub)));
  }
  if (aa < ab) {
    uint32_t t = ua; ua = ub; ub = t;
    t = aa; aa = ab; ab = t;
  }
  const uint32_t sign = ua & 0x80000000u;
  const uint32_t ea_raw = aa >> 23, eb_raw = ab >> 23;
  uint32_t ea = ea_raw ? ea_raw : 1u, eb = eb_raw ? eb_raw : 1u;
  uint32_t ma = (ea_raw ? ((aa & 0x7FFFFFu) | 0x800000u) : (aa & 0x7FFFFFu)) << 2;
  uint32_t mb = (eb_raw ? ((ab & 0x7FFFFFu) | 0x800000u) : (ab & 0x7FFFFFu)) << 2;
  const uint32_t diff = ea - eb;
  if (diff >= 31u) mb = mb ? 1u : 0u;
  else if (diff > 0u) mb = (mb >> diff) | ((mb & ((1u << diff) - 1u)) ? 1u : 0u);
  uint32_t m;
  if (((ua ^ ub) >> 31) == 0u) {
    m = ma + mb;
    if (m >= (1u << 26)) { m = (m >> 1) | (m & 1u); ea++; }
  } else {
    m = ma - mb;
    while (m < (1u << 25) && ea > 1u) { m <<= 1; ea--; }
  }
  if (ea >= 255u) return sign | 0x7F800000u;
  const uint32_t gs = m & 3u;
  const uint32_t sig = (m >> 2) + ((gs > 2u || (gs == 2u && ((m >> 2) & 1u))) ? 1u : 0u);
  const uint32_t em = ((ea - 1u) << 23) + sig;
  return em >= 0x7F800000u ? (sign | 0x7F800000u) : (sign | em);
}

/* F6: Host quieted NaN payload passthrough omitting canonical `emu::kNan` (`0x7FFFFFFFu`). */
uint32_t mutant_f6_raw_nan_payload(uint32_t ua, uint32_t ub) {
  const uint32_t aa = ua & 0x7FFFFFFFu, ab = ub & 0x7FFFFFFFu;
  if (aa > 0x7F800000u) return ua | 0x00400000u;
  if (ab > 0x7F800000u) return (ub ^ 0x80000000u) | 0x00400000u;
  return u32_of(__fsub_rn(f32_of(ua), f32_of(ub)));
}

struct ExactVector {
  const char* name;
  uint32_t ua;
  uint32_t ub;
  uint32_t expected;
};

std::vector<uint32_t> build_boundary_corpus() {
  std::vector<uint32_t> v = {
      0x00000000u, 0x80000000u, /* +0, -0 */
      0x00000001u, 0x80000001u, /* +-FLT_TRUE_MIN (2^-149) */
      0x00000002u, 0x80000002u,
      0x00000003u, 0x80000003u,
      0x003FFFFFu, 0x803FFFFFu,
      0x00400000u, 0x80400000u,
      0x007FFFFEu, 0x807FFFFEu,
      0x007FFFFFu, 0x807FFFFFu, /* +-max subnormal */
      0x00800000u, 0x80800000u, /* +-FLT_MIN (2^-126) */
      0x00800001u, 0x80800001u,
      0x00FFFFFFu, 0x80FFFFFFu,
      0x01000000u, 0x81000000u,
      0x33000000u, 0xB3000000u, /* +-2^-25 */
      0x337FFFFFu, 0xB37FFFFFu,
      0x33800000u, 0xB3800000u, /* +-2^-24 */
      0x33BFFFFFu, 0xB3BFFFFFu, /* borrow-sticky boundary */
      0x33C00000u, 0xB3C00000u, /* +-1.5 * 2^-24 */
      0x34000000u, 0xB4000000u, /* +-2^-23 */
      0x34400000u, 0xB4400000u,
      0x3EFFFFFFu, 0xBEFFFFFFu,
      0x3F000000u, 0xBF000000u, /* +-0.5 */
      0x3F7FFFFEu, 0xBF7FFFFEu,
      0x3F7FFFFFu, 0xBF7FFFFFu, /* +-(1 - 2^-24) */
      0x3F800000u, 0xBF800000u, /* +-1.0 */
      0x3F800001u, 0xBF800001u, /* +-(1 + 2^-23) */
      0x3F800002u, 0xBF800002u,
      0x3F801000u, 0x3F802000u, /* contraction operands */
      0x4053FFFFu, 0x40540000u, /* K14 rel_logit boundary */
      0x72FFFFFFu, 0xF2FFFFFFu,
      0x73000000u, 0xF3000000u, /* +-2^103 (0.5 ULP of FLT_MAX) */
      0x73000001u, 0xF3000001u,
      0x7F7FFFFEu, 0xFF7FFFFEu,
      0x7F7FFFFFu, 0xFF7FFFFFu, /* +-FLT_MAX */
      0x7F800000u, 0xFF800000u, /* +-inf */
      0x7F800001u, 0xFF800001u, /* +-sNaN (min payload) */
      0x7FBFFFFFu, 0xFFBFFFFFu, /* +-sNaN (max payload) */
      0x7FC00000u, 0xFFC00000u, /* +-default qNaN */
      0x7FC01234u, 0xFFC01234u, /* +-payload qNaN */
      0x7FFFFFFFu, 0xFFFFFFFFu, /* +-all-ones qNaN */
  };
  uint64_t s = 0xD1B54A32D192ED03ull;
  while (v.size() < 512u) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    v.push_back((uint32_t)(s >> 32));
  }
  return v;
}

__attribute__((noinline)) uint32_t eval_uncontracted_fsub(float v, float corr) {
  return u32_of(__fsub_rn(v * v, corr));
}

/* F4: Keep `v * v - corr` in a single expression so both GCC and Clang contract it into hardware FMA
 * when target FMA contraction is enabled. */
__attribute__((noinline)) uint32_t eval_mutant_f4_inline(float v, float corr) {
  return u32_of(emu::result(v * v - corr));
}

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = (argc >= 2) ? argv[1] : "standard";
  const std::string json_out = (argc >= 3) ? argv[2] : "";
  require(mode == "standard" || mode == "fast_contract" || mode == "fast_contract_no_target_fma", "unknown mode");

  std::fesetround(FE_TONEAREST);

  /* 1. Hand-computed exact IEEE-754 / PTX sub.rn.f32 edge vectors. */
  const ExactVector exact_cases[] = {
      /* Signed zeros */
      {"pos0_sub_pos0", 0x00000000u, 0x00000000u, 0x00000000u},
      {"pos0_sub_neg0", 0x00000000u, 0x80000000u, 0x00000000u},
      {"neg0_sub_pos0", 0x80000000u, 0x00000000u, 0x80000000u},
      {"neg0_sub_neg0", 0x80000000u, 0x80000000u, 0x00000000u},
      {"pos0_sub_pos1", 0x00000000u, 0x3F800000u, 0xBF800000u},
      {"neg0_sub_pos1", 0x80000000u, 0x3F800000u, 0xBF800000u},
      /* Cancellation to +0.0f */
      {"cancel_pos_norm", 0x3F800000u, 0x3F800000u, 0x00000000u},
      {"cancel_neg_norm", 0xBF800000u, 0xBF800000u, 0x00000000u},
      {"cancel_min_subnorm", 0x00000001u, 0x00000001u, 0x00000000u},
      {"cancel_max_finite", 0x7F7FFFFFu, 0x7F7FFFFFu, 0x00000000u},
      /* Infinities */
      {"pinf_sub_pinf_nan", 0x7F800000u, 0x7F800000u, 0x7FFFFFFFu},
      {"ninf_sub_ninf_nan", 0xFF800000u, 0xFF800000u, 0x7FFFFFFFu},
      {"pinf_sub_ninf_pinf", 0x7F800000u, 0xFF800000u, 0x7F800000u},
      {"ninf_sub_pinf_ninf", 0xFF800000u, 0x7F800000u, 0xFF800000u},
      {"finite_sub_pinf", 0x3F800000u, 0x7F800000u, 0xFF800000u},
      {"finite_sub_ninf", 0x3F800000u, 0xFF800000u, 0x7F800000u},
      /* Quiet and signaling NaNs */
      {"snan_pos_lhs", 0x7F800001u, 0x3F800000u, 0x7FFFFFFFu},
      {"snan_neg_lhs", 0xFF800001u, 0x3F800000u, 0x7FFFFFFFu},
      {"snan_pos_rhs", 0x3F800000u, 0x7F800001u, 0x7FFFFFFFu},
      {"snan_neg_rhs", 0x3F800000u, 0xFF800001u, 0x7FFFFFFFu},
      {"qnan_payload_rhs", 0x00000000u, 0xFFC01234u, 0x7FFFFFFFu},
      /* Subnormals and gradual underflow */
      {"flt_min_sub_min_subnorm", 0x00800000u, 0x00000001u, 0x007FFFFFu},
      {"max_subnorm_sub_neg_min_subnorm", 0x007FFFFFu, 0x80000001u, 0x00800000u},
      {"adjacent_flt_min_to_neg_min_subnorm", 0x00800000u, 0x00800001u, 0x80000001u},
      /* RNE halfway ties and borrow-sticky boundary */
      {"rne_tie_even_down", 0x3F800000u, 0xB3800000u, 0x3F800000u}, /* 1.0 - (-2^-24) -> tie at bit 0=0 -> 1.0 */
      {"rne_tie_odd_up", 0x3F800001u, 0xB3800000u, 0x3F800002u},    /* (1+2^-23) - (-2^-24) -> tie at bit 0=1 -> +2^-22 */
      {"rne_above_half_ulp_up", 0x3F800000u, 0xB3C00000u, 0x3F800001u}, /* 1.0 - (-0.75*2^-23) -> 0x3F800001 */
      {"rne_1p5_ulp_tie_odd_up", 0x3F800000u, 0xB4400000u, 0x3F800002u}, /* 1.0 - (-1.5*2^-23) -> 0x3F800002 */
      {"borrow_sticky_boundary", 0x3F800000u, 0x33BFFFFFu, 0x3F7FFFFFu}, /* 1.0 - (1.5*2^-24 - 2^-47) -> 1.0 - 2^-24 */
      {"borrow_exact_tie_even", 0x3F800000u, 0x33C00000u, 0x3F7FFFFEu},  /* 1.0 - 1.5*2^-24 -> tie -> 1.0 - 2*2^-24 */
      /* Overflow boundary around FLT_MAX */
      {"flt_max_below_tie_stays_finite", 0x7F7FFFFFu, 0xF2FFFFFFu, 0x7F7FFFFFu},
      {"flt_max_exact_tie_overflows_inf", 0x7F7FFFFFu, 0xF3000000u, 0x7F800000u},
      /* Speculative Decode l1_draft_screen.cu:248,287 margin-shrink witness: best - __fmul_rn(margin, factor) */
      {"m2_l1_margin_shrink_witness", 0x3F801000u, u32_of(emu::mul_rn(f32_of(0x3F800800u), f32_of(0x3F800800u))), 0x00000000u},
  };

  for (const auto& c : exact_cases) {
    const uint32_t got = u32_of(__fsub_rn(f32_of(c.ua), f32_of(c.ub)));
    require(got == c.expected, c.name);
  }

  /* 2. Exhaustive 512 x 512 = 262,144 boundary Cartesian cross-check against FP64 reference. */
  const std::vector<uint32_t> corpus = build_boundary_corpus();
  require(corpus.size() == 512u, "corpus size");
  uint64_t pairs_checked = 0;
  for (uint32_t ua : corpus) {
    for (uint32_t ub : corpus) {
      const uint32_t got = u32_of(__fsub_rn(f32_of(ua), f32_of(ub)));
      const uint32_t want = ref_fp64_sub_rn(ua, ub);
      if (got != want) {
        std::fprintf(stderr, "Cartesian mismatch ua=%08x ub=%08x got=%08x want=%08x\n", ua, ub, got, want);
        std::exit(1);
      }
      pairs_checked++;
    }
  }

  /* 3. Host FPU dynamic rounding-mode immunity (`FE_TOWARDZERO`, `FE_UPWARD`, `FE_DOWNWARD`). */
  for (int rmode : {FE_TOWARDZERO, FE_UPWARD, FE_DOWNWARD}) {
    std::fesetround(rmode);
    for (size_t i = 0; i < 64u; ++i) {
      for (size_t j = 0; j < 64u; ++j) {
        const uint32_t ua = corpus[i], ub = corpus[j];
        const uint32_t got = u32_of(__fsub_rn(f32_of(ua), f32_of(ub)));
        std::fesetround(FE_TONEAREST);
        const uint32_t want = ref_fp64_sub_rn(ua, ub);
        std::fesetround(rmode);
        require(got == want, "dynamic fesetround altered __fsub_rn");
      }
    }
  }
  std::fesetround(FE_TONEAREST);

  /* 4. Unintended FMA contraction barrier check: uncontracted __fsub_rn assertion is unconditional;
   * only the F4 single-expression contraction expectation is gated on target FMA availability. */
  volatile float cv_vol = 1.0f + 0x1p-12f;
  volatile float cc_vol = 1.0f + 0x1p-11f;
  const float cv = cv_vol;
  const float cc = cc_vol;
  const uint32_t uncontracted_bits = eval_uncontracted_fsub(cv, cc);
  require(uncontracted_bits == 0x00000000u, "__fsub_rn contracted v*v - corr into FMA");
  const uint32_t mutant_f4_bits = eval_mutant_f4_inline(cv, cc);
  const char* f4_status = "not-applicable-contract-off";
  if (mode == "fast_contract") {
    require(mutant_f4_bits == 0x33800000u, "expected single-expression v*v - corr to contract when target has FMA");
    f4_status = "caught-target-FMA";
  } else if (mode == "fast_contract_no_target_fma") {
    require(mutant_f4_bits == 0x00000000u, "unexpected contraction when target reported no FMA");
    f4_status = "skipped-no-target-FMA";
  } else {
    require(mutant_f4_bits == 0x00000000u, "unexpected contraction under -ffp-contract=off");
  }

  /* 5. Verify all 5 bit-level planted falsifiers (F1, F2, F3, F5, F6) with exact predicted first mismatches. */
  const uint32_t f1_got = mutant_f1_neg_zero_cancel(0x3F800000u, 0x3F800000u);
  const uint32_t f2_got = mutant_f2_ftz(0x00800000u, 0x00000001u);
  const uint32_t f3_got = mutant_f3_rtz(0x3F800001u, 0xB3800000u);
  const uint32_t f5_got = mutant_f5_2bit_gs(0x3F800000u, 0x33BFFFFFu);
  const uint32_t f6_got = mutant_f6_raw_nan_payload(0xFF800001u, 0x3F800000u);

  require(f1_got == 0x80000000u, "F1 predicted mismatch");
  require(f2_got == 0x00800000u, "F2 predicted mismatch");
  require(f3_got == 0x3F800001u, "F3 predicted mismatch");
  require(f5_got == 0x3F7FFFFEu, "F5 predicted mismatch");
  require(f6_got == 0xFFC00001u, "F6 predicted mismatch");

  /* 6. Fiber-grid warp execution sanity check (`1 x 64` threads using `__fsub_rn`). */
  alignas(128) static thread_local uint32_t smem_guard[2048];
  uint32_t lane_out[64] = {};
  emu::shared_region(smem_guard, sizeof smem_guard);
  emu::run_grid(1, 64, 0, [&] {
    const uint32_t t = emu::B.cur->tid.x;
    lane_out[t] = u32_of(__fsub_rn(f32_of(corpus[t]), f32_of(corpus[63u - t])));
  });
  for (uint32_t t = 0; t < 64u; ++t) {
    require(lane_out[t] == ref_fp64_sub_rn(corpus[t], corpus[63u - t]), "fiber grid __fsub_rn mismatch");
  }

  if (!json_out.empty()) {
    FILE* fp = std::fopen(json_out.c_str(), "wb");
    require(fp != nullptr, "cannot open json_out");
    std::fprintf(fp, "{\n");
    std::fprintf(fp, "  \"mode\": \"%s\",\n", mode.c_str());
    std::fprintf(fp, "  \"exact_named_vectors_passed\": %zu,\n", sizeof(exact_cases) / sizeof(exact_cases[0]));
    std::fprintf(fp, "  \"cartesian_pairs_passed\": %llu,\n", (unsigned long long)pairs_checked);
    std::fprintf(fp, "  \"dynamic_rounding_modes_checked\": 3,\n");
    std::fprintf(fp, "  \"fiber_lanes_checked\": 64,\n");
    std::fprintf(fp, "  \"uncontracted_fsub_bits\": \"%08x\",\n", uncontracted_bits);
    std::fprintf(fp, "  \"mutant_f4_inline_bits\": \"%08x\",\n", mutant_f4_bits);
    std::fprintf(fp, "  \"f4_status\": \"%s\",\n", f4_status);
    std::fprintf(fp, "  \"falsifiers\": {\n");
    std::fprintf(fp, "    \"F1_neg_zero_cancel\": {\"ua\":\"3f800000\",\"ub\":\"3f800000\",\"expected\":\"00000000\",\"got\":\"%08x\"},\n", f1_got);
    std::fprintf(fp, "    \"F2_subnormal_ftz\": {\"ua\":\"00800000\",\"ub\":\"00000001\",\"expected\":\"007fffff\",\"got\":\"%08x\"},\n", f2_got);
    std::fprintf(fp, "    \"F3_rtz_tie\": {\"ua\":\"3f800001\",\"ub\":\"b3800000\",\"expected\":\"3f800002\",\"got\":\"%08x\"},\n", f3_got);
    std::fprintf(fp, "    \"F5_missing_round_2bit_gs\": {\"ua\":\"3f800000\",\"ub\":\"33bfffff\",\"expected\":\"3f7fffff\",\"got\":\"%08x\"},\n", f5_got);
    std::fprintf(fp, "    \"F6_raw_nan_payload\": {\"ua\":\"ff800001\",\"ub\":\"3f800000\",\"expected\":\"7fffffff\",\"got\":\"%08x\"}\n", f6_got);
    std::fprintf(fp, "  }\n}\n");
    std::fclose(fp);
  }

  std::printf("PASS fsub_rn_oracle (%s, f4=%s): %zu exact + %llu cartesian pairs\n",
              mode.c_str(),
              f4_status,
              sizeof(exact_cases) / sizeof(exact_cases[0]),
              (unsigned long long)pairs_checked);
  return 0;
}
