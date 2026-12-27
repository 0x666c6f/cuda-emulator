/* fdiv_rn_oracle.cpp: Standalone verification, Sparkplug hosttest `division::*` suite, and red-falsifier
 * checks for `emu::div_rn`, `__fdiv_rn`, and `emu_div` (`div.rn.f32`) in the Sparkplug CUDA Functional Emulator.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include "fdiv_rn.h"
#include "fsub_rn.h"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "api.h"
#include "cuda_emu.h"

extern "C" uint32_t emu_div(uint32_t a, uint32_t b);

namespace {

constexpr uint32_t kSign = 0x80000000u;
constexpr uint32_t kOne = 0x3F800000u;
constexpr uint32_t kInf = 0x7F800000u;

void require(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "fdiv_rn_oracle FAIL: %s\n", msg);
    std::exit(1);
  }
}

uint32_t u32_of(float x) { return emu::bits<uint32_t>(x); }
float f32_of(uint32_t u) { return emu::bits<float>(u); }

/* Independent FP64 exact-quotient reference (double-rounding-free for IEEE-754 binary32 division:
 * for 24-bit significands ma, mb, any non-midpoint ma/mb lies at distance > 2^-48 from every 25-bit
 * binary32 midpoint, exceeding FP64's 2^-53 half-ULP by >= 32x, and all FP32 subnormal quotients
 * down to 2^-276 are normal in FP64). Must be called under FE_TONEAREST. */
__attribute__((noinline)) uint32_t ref_fp64_div_rn(uint32_t ua, uint32_t ub) {
  const uint32_t aa = ua & 0x7FFFFFFFu;
  const uint32_t ab = ub & 0x7FFFFFFFu;
  const uint32_t sign = (ua ^ ub) & kSign;
  if (aa > kInf || ab > kInf) return emu::kNan;
  if ((aa == 0u && ab == 0u) || (aa == kInf && ab == kInf)) return emu::kNan;
  if (ab == 0u || aa == kInf) return sign | kInf;
  if (aa == 0u || ab == kInf) return sign;
  volatile double da = (double)f32_of(ua);
  volatile double db = (double)f32_of(ub);
  volatile float q = (float)(da / db);
  return u32_of(emu::result(q));
}

/* Division-free FP64 binary-search nearest-even oracle matching Sparkplug hosttest `division::nearest`. */
uint32_t nearest_by_exact_products(uint32_t a, uint32_t b) {
  const double da = (double)f32_of(a);
  const double db = (double)f32_of(b);
  uint32_t lo = 0u;
  uint32_t hi = kInf;
  while (hi - lo > 1u) {
    const uint32_t mid = lo + (hi - lo) / 2u;
    if ((double)f32_of(mid) * db <= da) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  const double upper = (hi == kInf) ? std::ldexp(1.0, 128) : (double)f32_of(hi);
  const double boundary = ((double)f32_of(lo) + upper) * 0.5 * db;
  if (da > boundary || (da == boundary && (lo & 1u) != 0u)) return hi;
  return lo;
}

void check_four_signs(uint32_t a, uint32_t b, uint32_t magnitude) {
  for (uint32_t x : {a, a | kSign}) {
    for (uint32_t y : {b, b | kSign}) {
      const uint32_t expected = (magnitude == emu::kNan) ? emu::kNan : (magnitude | ((x ^ y) & kSign));
      const uint32_t got_abi = emu_div(x, y);
      const uint32_t got_inl = u32_of(__fdiv_rn(f32_of(x), f32_of(y)));
      if (got_abi != expected || got_inl != expected) {
        std::fprintf(stderr, "sign-quad mismatch %08x / %08x: abi=%08x inl=%08x want=%08x\n", x, y, got_abi, got_inl, expected);
        std::exit(1);
      }
    }
  }
}

/* ---- Planted Mutants / Red Falsifiers --------------------------------------------------------- */

/* F1: Multiply by rounded reciprocal (`a * (1.0f / b)`), wrong at 5.0f / 3.0f (0x3FD55556 vs 0x3FD55555). */
__attribute__((noinline)) uint32_t mutant_f1_reciprocal_mul(uint32_t ua, uint32_t ub) {
  volatile float a = f32_of(ua);
  volatile float b = f32_of(ub);
  volatile float inv = 1.0f / b;
  volatile float prod = a * inv;
  return u32_of(emu::result(prod));
}

/* F2: Subnormal flush-to-zero (FTZ) on inputs and outputs. */
uint32_t mutant_f2_ftz(uint32_t ua, uint32_t ub) {
  if ((ua & kInf) == 0u) ua &= kSign;
  if ((ub & kInf) == 0u) ub &= kSign;
  uint32_t out = emu_div(ua, ub);
  if ((out & kInf) == 0u) out &= kSign;
  return out;
}

/* F3: Round-toward-zero (RTZ) instead of round-to-nearest-even (RNE). */
uint32_t mutant_f3_rtz(uint32_t ua, uint32_t ub) {
  const uint32_t aa = ua & 0x7FFFFFFFu, ab = ub & 0x7FFFFFFFu;
  if (aa >= kInf || ab >= kInf || aa == 0u || ab == 0u) return emu_div(ua, ub);
  const int saved = std::fegetround();
  std::fesetround(FE_TOWARDZERO);
  volatile double da = (double)f32_of(ua);
  volatile double db = (double)f32_of(ub);
  volatile float r = (float)(da / db);
  std::fesetround(saved);
  return u32_of(emu::result(r));
}

/* F5: Dropped remainder sticky bit (`rem != 0` omitted): at `0x3FC00004 / 0x3FC00000`
 * (`(1.5 + 4*2^-23) / 1.5 = 1 + (2 + 2/3)*2^-23`), `q >> 2` has even LSB (`0x800002`) and `(q & 3) == 2`,
 * so omitting `rem != 0` creates a false tie to even (`0x3F800002` instead of `0x3F800003`). */
uint32_t mutant_f5_drop_rem_sticky(uint32_t ua, uint32_t ub) {
  const uint32_t sign = (ua ^ ub) & kSign;
  const uint32_t aa = ua & 0x7FFFFFFFu, ab = ub & 0x7FFFFFFFu;
  if (aa == 0u || ab == 0u || aa >= kInf || ab >= kInf) return emu_div(ua, ub);
  const uint32_t ea_raw = aa >> 23, eb_raw = ab >> 23;
  int32_t ea = ea_raw ? ((int32_t)ea_raw - 127) : (-126 - (__builtin_clz(aa) - 8));
  uint32_t ma = ea_raw ? ((aa & 0x7FFFFFu) | 0x800000u) : (aa << (__builtin_clz(aa) - 8));
  int32_t eb = eb_raw ? ((int32_t)eb_raw - 127) : (-126 - (__builtin_clz(ab) - 8));
  uint32_t mb = eb_raw ? ((ab & 0x7FFFFFu) | 0x800000u) : (ab << (__builtin_clz(ab) - 8));
  int32_t eq = ea - eb;
  uint64_t num = (uint64_t)ma << 25;
  if (ma < mb) { num <<= 1; eq -= 1; }
  if (eq > 127) return sign | kInf;
  const uint64_t q = num / (uint64_t)mb;
  uint64_t qs = q << 1; /* BUG: omitted `| (rem ? 1ull : 0ull)` */
  int32_t biased = eq + 127;
  if (biased <= 0) {
    const uint32_t rshift = (uint32_t)(1 - biased);
    qs = (rshift >= 30u) ? (qs ? 1ull : 0ull) : ((qs >> rshift) | ((qs & ((1ull << rshift) - 1ull)) ? 1ull : 0ull));
    biased = 1;
  }
  const uint64_t r3 = qs & 7ull;
  const uint32_t round_up = (r3 > 4ull || (r3 == 4ull && ((qs >> 3) & 1ull) != 0ull)) ? 1u : 0u;
  const uint32_t em = ((uint32_t)(biased - 1) << 23) + (uint32_t)(qs >> 3) + round_up;
  return em >= kInf ? (sign | kInf) : (sign | em);
}

/* F6: Raw quieted/signed NaN payload passthrough omitting canonical `emu::kNan` (`0x7FFFFFFFu`). */
uint32_t mutant_f6_raw_nan_payload(uint32_t ua, uint32_t ub) {
  const uint32_t aa = ua & 0x7FFFFFFFu, ab = ub & 0x7FFFFFFFu;
  if (aa > kInf) return ua | 0x00400000u;
  if (ab > kInf) return ub | 0x00400000u;
  if (aa == 0u && ab == 0u) return ((ua ^ ub) & kSign) | 0x7FC00000u;
  return emu_div(ua, ub);
}

/* F4: Single-expression plain `v / d` susceptible to `-freciprocal-math` rewrite (`v * (1.0f / d)`)
 * when target compiler reciprocal optimization is enabled, contrasted against `__fdiv_rn(v, d)`. */
__attribute__((noinline)) uint32_t eval_unrewritten_fdiv(float v, float d) {
  return u32_of(__fdiv_rn(v, d));
}

__attribute__((noinline)) uint32_t eval_mutant_f4_plain_div(float v, float d) {
  return u32_of(emu::result(v / d));
}

struct ExactVector {
  const char* name;
  uint32_t ua;
  uint32_t ub;
  uint32_t expected;
};

std::vector<uint32_t> build_boundary_corpus() {
  std::vector<uint32_t> v = {
      0x00000000u, 0x80000000u,
      0x00000001u, 0x80000001u,
      0x00000002u, 0x80000002u,
      0x00000003u, 0x80000003u,
      0x00000005u, 0x80000005u,
      0x003FFFFFu, 0x803FFFFFu,
      0x00400000u, 0x80400000u,
      0x007FFFFEu, 0x807FFFFEu,
      0x007FFFFFu, 0x807FFFFFu,
      0x00800000u, 0x80800000u,
      0x00800001u, 0x80800001u,
      0x00FFFFFFu, 0x80FFFFFFu,
      0x01000000u, 0x81000000u,
      0x33800000u, 0xB3800000u,
      0x3F000000u, 0xBF000000u,
      0x3F7FFFFFu, 0xBF7FFFFFu,
      0x3F800000u, 0xBF800000u,
      0x3F800001u, 0xBF800001u,
      0x3FC00000u, 0x3FC00004u,
      0x3FFFFFFFu, 0x40000000u,
      0x40000001u, 0x40400000u,
      0x40800000u, 0x40A00000u,
      0x40E00000u, 0xC0E00000u,
      0x7E7FFFFFu, 0xFE7FFFFFu,
      0x7F7FFFFEu, 0xFF7FFFFEu,
      0x7F7FFFFFu, 0xFF7FFFFFu,
      0x7F800000u, 0xFF800000u,
      0x7F800001u, 0xFF800001u,
      0x7FBFFFFFu, 0xFFBFFFFFu,
      0x7FC00000u, 0xFFC00000u,
      0x7FC12345u, 0xFFC12345u,
      0x7FFFFFFFu, 0xFFFFFFFFu,
  };
  uint64_t s = 0x9E3779B97F4A7C15ull;
  while (v.size() < 512u) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    v.push_back((uint32_t)(s >> 32));
  }
  return v;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string mode = (argc >= 2) ? argv[1] : "standard";
  const std::string json_out = (argc >= 3) ? argv[2] : "";
  require(mode == "standard" || mode == "fast_recip" || mode == "fast_no_target_recip", "unknown mode");

  if (mode == "standard") {
    emu::require_build();
  }
  std::fesetround(FE_TONEAREST);

  /* 1. C++ port of the Sparkplug hosttest `division::*` three-test suite (on both `emu_div` and `__fdiv_rn`). */
  /* 1a. division::signs_and_invalid_operations */
  const uint32_t special_triples[][3] = {
      {0u, 0u, emu::kNan},
      {kInf, kInf, emu::kNan},
      {kOne, 0u, kInf},
      {kInf, 0u, kInf},
      {kInf, kOne, kInf},
      {0u, kOne, 0u},
      {0u, kInf, 0u},
      {kOne, kInf, 0u},
  };
  for (const auto& t : special_triples) check_four_signs(t[0], t[1], t[2]);
  for (uint32_t nan : {kInf + 1u, 0x7FC12345u}) {
    for (uint32_t v : {0u, kOne, kInf, nan}) {
      check_four_signs(nan, v, emu::kNan);
      check_four_signs(v, nan, emu::kNan);
    }
  }

  /* 1b. division::one_rounding_even_at_underflow */
  const uint32_t two = 0x40000000u;
  const uint32_t underflow_triples[][3] = {
      {0x40A00000u, 0x40400000u, 0x3FD55555u}, /* 5 / 3 */
      {1u, 1u, kOne},
      {1u, two + 1u, 0u},
      {1u, two, 0u},
      {1u, two - 1u, 1u},
      {3u, two, 2u},
      {5u, two, 2u},
      {0x00FFFFFFu, two, 0x00800000u}, /* tie between last subnormal and first normal */
      {kInf - 1u, kOne, kInf - 1u},
      {kInf - 1u, kOne - 1u, kInf},
  };
  for (const auto& t : underflow_triples) check_four_signs(t[0], t[1], t[2]);

  /* 1c. division::every_finite_exponent_pair_against_exact_products (255 x 255 x 4 = 260,100 pairs) */
  uint32_t lcg = 1u;
  auto next_operand = [&](uint32_t exp) -> uint32_t {
    lcg = lcg * 1664525u + 1013904223u;
    const uint32_t mant = (lcg >> 9) ? (lcg >> 9) : 1u;
    return (exp << 23) | mant;
  };
  uint64_t hosttest_exp_pairs = 0;
  for (uint32_t ea = 0u; ea < 255u; ++ea) {
    for (uint32_t eb = 0u; eb < 255u; ++eb) {
      const uint32_t a = next_operand(ea);
      const uint32_t b = next_operand(eb);
      check_four_signs(a, b, nearest_by_exact_products(a, b));
      hosttest_exp_pairs += 4u;
    }
  }
  require(hosttest_exp_pairs == 260100ull, "hosttest exponent pair count");

  /* 2. Named IEEE-754 / PTX div.rn.f32 edge vectors + Sparkplug sampler_math.cuh rel_logit witness. */
  const ExactVector exact_cases[] = {
      {"pos0_div_pos0_nan", 0x00000000u, 0x00000000u, 0x7FFFFFFFu},
      {"neg0_div_pos0_nan", 0x80000000u, 0x00000000u, 0x7FFFFFFFu},
      {"pos0_div_neg0_nan", 0x00000000u, 0x80000000u, 0x7FFFFFFFu},
      {"neg0_div_neg0_nan", 0x80000000u, 0x80000000u, 0x7FFFFFFFu},
      {"pinf_div_pinf_nan", 0x7F800000u, 0x7F800000u, 0x7FFFFFFFu},
      {"ninf_div_pinf_nan", 0xFF800000u, 0x7F800000u, 0x7FFFFFFFu},
      {"pos1_div_pos0_pinf", 0x3F800000u, 0x00000000u, 0x7F800000u},
      {"pos1_div_neg0_ninf", 0x3F800000u, 0x80000000u, 0xFF800000u},
      {"neg1_div_pos0_ninf", 0xBF800000u, 0x00000000u, 0xFF800000u},
      {"neg1_div_neg0_pinf", 0xBF800000u, 0x80000000u, 0x7F800000u},
      {"min_subnorm_div_neg0_ninf", 0x00000001u, 0x80000000u, 0xFF800000u},
      {"pos0_div_pos1_pos0", 0x00000000u, 0x3F800000u, 0x00000000u},
      {"neg0_div_pos1_neg0", 0x80000000u, 0x3F800000u, 0x80000000u},
      {"pos0_div_neg1_neg0", 0x00000000u, 0xBF800000u, 0x80000000u},
      {"neg0_div_neg1_pos0", 0x80000000u, 0xBF800000u, 0x00000000u},
      {"pos1_div_ninf_neg0", 0x3F800000u, 0xFF800000u, 0x80000000u},
      {"neg1_div_ninf_pos0", 0xBF800000u, 0xFF800000u, 0x00000000u},
      {"snan_lhs", 0x7F800001u, 0x3F800000u, 0x7FFFFFFFu},
      {"snan_neg_rhs", 0x3F800000u, 0xFF800001u, 0x7FFFFFFFu},
      {"qnan_payload", 0xFFC12345u, 0x00000000u, 0x7FFFFFFFu},
      {"five_thirds_single_round", 0x40A00000u, 0x40400000u, 0x3FD55555u},
      {"four_thirds_round_up", 0x40800000u, 0x40400000u, 0x3FAAAAABu},
      {"one_third_round_up", 0x3F800000u, 0x40400000u, 0x3EAAAAABu},
      {"one_seventh_rne", 0x3F800000u, 0x40E00000u, 0x3E124925u},
      {"rem_sticky_breaks_even_tie", 0x3FC00004u, 0x3FC00000u, 0x3F800003u},
      {"subnorm_half_tie_even_zero", 0x00000001u, 0x40000000u, 0x00000000u},
      {"neg_subnorm_underflow_neg0", 0x80000001u, 0x40000000u, 0x80000000u},
      {"subnorm_above_half_to_min", 0x00000001u, 0x3FFFFFFFu, 0x00000001u},
      {"subnorm_3_halves_tie_even_2", 0x00000003u, 0x40000000u, 0x00000002u},
      {"subnorm_5_halves_tie_even_2", 0x00000005u, 0x40000000u, 0x00000002u},
      {"subnorm_to_normal_tie_up", 0x00FFFFFFu, 0x40000000u, 0x00800000u},
      {"max_subnorm_div_min_subnorm", 0x007FFFFFu, 0x00000001u, 0x4AFFFFFEu},
      {"flt_max_div_one_stays_max", 0x7F7FFFFFu, 0x3F800000u, 0x7F7FFFFFu},
      {"flt_max_div_just_below_one_inf", 0x7F7FFFFFu, 0x3F7FFFFFu, 0x7F800000u},
  };
  for (const auto& c : exact_cases) {
    require(emu_div(c.ua, c.ub) == c.expected, c.name);
    require(u32_of(__fdiv_rn(f32_of(c.ua), f32_of(c.ub))) == c.expected, c.name);
  }

  /* Sparkplug sampler_math.cuh:44 witness: rel_logit(logit, t, best_over_t) = __fsub_rn(__fdiv_rn(logit, t), best_over_t). */
  const float best_over_t = f32_of(0x3FD55555u);
  require(u32_of(__fsub_rn(__fdiv_rn(5.0f, 3.0f), best_over_t)) == 0x00000000u, "sampler_math rel_logit exact zero");

  /* 3. Exhaustive 512 x 512 = 262,144 boundary Cartesian cross-check against FP64 reference. */
  const std::vector<uint32_t> corpus = build_boundary_corpus();
  require(corpus.size() == 512u, "corpus size");
  uint64_t pairs_checked = 0;
  for (uint32_t ua : corpus) {
    for (uint32_t ub : corpus) {
      const uint32_t got_inl = u32_of(__fdiv_rn(f32_of(ua), f32_of(ub)));
      const uint32_t got_abi = emu_div(ua, ub);
      const uint32_t want = ref_fp64_div_rn(ua, ub);
      if (got_inl != want || got_abi != want) {
        std::fprintf(stderr, "Cartesian mismatch ua=%08x ub=%08x inl=%08x abi=%08x want=%08x\n", ua, ub, got_inl, got_abi, want);
        std::exit(1);
      }
      pairs_checked++;
    }
  }

  /* 4. Host FPU dynamic rounding-mode immunity (`FE_TOWARDZERO`, `FE_UPWARD`, `FE_DOWNWARD`). */
  for (int rmode : {FE_TOWARDZERO, FE_UPWARD, FE_DOWNWARD}) {
    require(std::fesetround(rmode) == 0 && std::fegetround() == rmode, "rounding mode unavailable");
    for (size_t i = 0; i < 64u; ++i) {
      for (size_t j = 0; j < 64u; ++j) {
        const uint32_t ua = corpus[i], ub = corpus[j];
        const uint32_t got = u32_of(__fdiv_rn(f32_of(ua), f32_of(ub)));
        std::fesetround(FE_TONEAREST);
        const uint32_t want = ref_fp64_div_rn(ua, ub);
        std::fesetround(rmode);
        require(got == want, "dynamic fesetround altered __fdiv_rn");
      }
    }
  }
  std::fesetround(FE_TONEAREST);

  /* 5. Reciprocal-optimization barrier check: __fdiv_rn assertion is unconditional; F4 plain `v / d`
   * reciprocal expectation is gated on target compiler `-freciprocal-math` behavior. */
  volatile float v_vol = 5.0f;
  volatile float d_vol = 3.0f;
  const float vv = v_vol;
  const float dd = d_vol;
  const uint32_t unrewritten_bits = eval_unrewritten_fdiv(vv, dd);
  require(unrewritten_bits == 0x3FD55555u, "__fdiv_rn rewritten into reciprocal multiplication");
  const uint32_t mutant_f4_bits = eval_mutant_f4_plain_div(vv, dd);
  const char* f4_status = "not-applicable-standard";
  if (mode == "fast_recip") {
    require(mutant_f4_bits == 0x3FD55556u, "expected plain v / d to rewrite under -freciprocal-math");
    f4_status = "caught-target-recip";
  } else if (mode == "fast_no_target_recip") {
    require(mutant_f4_bits == 0x3FD55555u, "unexpected reciprocal rewrite when probe reported none");
    f4_status = "skipped-no-target-recip";
  } else {
    require(mutant_f4_bits == 0x3FD55555u, "unexpected reciprocal rewrite in standard mode");
  }

  /* 6. Verify all 5 unconditional bit-level planted falsifiers (F1, F2, F3, F5, F6). */
  const uint32_t f1_got = mutant_f1_reciprocal_mul(0x40A00000u, 0x40400000u);
  const uint32_t f2_got = mutant_f2_ftz(0x00000001u, 0x3F800000u);
  const uint32_t f3_got = mutant_f3_rtz(0x40800000u, 0x40400000u);
  const uint32_t f5_got = mutant_f5_drop_rem_sticky(0x3FC00004u, 0x3FC00000u);
  const uint32_t f6_got = mutant_f6_raw_nan_payload(0xFF800001u, 0x3F800000u);

  require(f1_got == 0x3FD55556u, "F1 predicted mismatch");
  require(f2_got == 0x00000000u, "F2 predicted mismatch");
  require(f3_got == 0x3FAAAAAAu, "F3 predicted mismatch");
  require(f5_got == 0x3F800002u, "F5 predicted mismatch");
  require(f6_got == 0xFFC00001u, "F6 predicted mismatch");

  /* 7. Fiber-grid warp execution check (`1 x 64` threads calling `__fdiv_rn`). */
  alignas(128) static thread_local uint32_t smem_guard[2048];
  uint32_t lane_out[64] = {};
  emu::shared_region(smem_guard, sizeof smem_guard);
  emu::run_grid(1, 64, 0, [&] {
    const uint32_t t = emu::B.cur->tid.x;
    lane_out[t] = u32_of(__fdiv_rn(f32_of(corpus[t]), f32_of(corpus[63u - t])));
  });
  for (uint32_t t = 0; t < 64u; ++t) {
    require(lane_out[t] == ref_fp64_div_rn(corpus[t], corpus[63u - t]), "fiber grid __fdiv_rn mismatch");
  }

  if (!json_out.empty()) {
    FILE* fp = std::fopen(json_out.c_str(), "wb");
    require(fp != nullptr, "cannot open json_out");
    std::fprintf(fp, "{\n");
    std::fprintf(fp, "  \"mode\": \"%s\",\n", mode.c_str());
    std::fprintf(fp, "  \"hosttest_division_exponent_pairs_passed\": %llu,\n", (unsigned long long)hosttest_exp_pairs);
    std::fprintf(fp, "  \"exact_named_vectors_passed\": %zu,\n", sizeof(exact_cases) / sizeof(exact_cases[0]));
    std::fprintf(fp, "  \"cartesian_pairs_passed\": %llu,\n", (unsigned long long)pairs_checked);
    std::fprintf(fp, "  \"dynamic_rounding_modes_checked\": 3,\n");
    std::fprintf(fp, "  \"fiber_lanes_checked\": 64,\n");
    std::fprintf(fp, "  \"unrewritten_fdiv_bits\": \"%08x\",\n", unrewritten_bits);
    std::fprintf(fp, "  \"mutant_f4_plain_div_bits\": \"%08x\",\n", mutant_f4_bits);
    std::fprintf(fp, "  \"f4_status\": \"%s\",\n", f4_status);
    std::fprintf(fp, "  \"falsifiers\": {\n");
    std::fprintf(fp, "    \"F1_reciprocal_mul\": {\"ua\":\"40a00000\",\"ub\":\"40400000\",\"expected\":\"3fd55555\",\"got\":\"%08x\"},\n", f1_got);
    std::fprintf(fp, "    \"F2_subnormal_ftz\": {\"ua\":\"00000001\",\"ub\":\"3f800000\",\"expected\":\"00000001\",\"got\":\"%08x\"},\n", f2_got);
    std::fprintf(fp, "    \"F3_rtz_rounding\": {\"ua\":\"40800000\",\"ub\":\"40400000\",\"expected\":\"3faaaaab\",\"got\":\"%08x\"},\n", f3_got);
    std::fprintf(fp, "    \"F5_drop_rem_sticky\": {\"ua\":\"3fc00004\",\"ub\":\"3fc00000\",\"expected\":\"3f800003\",\"got\":\"%08x\"},\n", f5_got);
    std::fprintf(fp, "    \"F6_raw_nan_payload\": {\"ua\":\"ff800001\",\"ub\":\"3f800000\",\"expected\":\"7fffffff\",\"got\":\"%08x\"}\n", f6_got);
    std::fprintf(fp, "  }\n}\n");
    std::fclose(fp);
  }

  std::printf("PASS fdiv_rn_oracle (%s, f4=%s): %llu hosttest + %zu exact + %llu cartesian pairs\n",
              mode.c_str(),
              f4_status,
              (unsigned long long)hosttest_exp_pairs,
              sizeof(exact_cases) / sizeof(exact_cases[0]),
              (unsigned long long)pairs_checked);
  return 0;
}
