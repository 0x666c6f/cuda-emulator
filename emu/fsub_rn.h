/* fsub_rn.h: Exact-once IEEE-754 binary32 round-to-nearest-even subtraction (`sub.rn.f32` / `__fsub_rn`)
 * for the Sparkplug CUDA Functional Emulator.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure integer bit-level implementation and scope boundaries:
 *   - Preserves subnormal inputs and gradual underflow (PTX `sub.rn.f32` without `.ftz`).
 *   - Canonicalizes any quiet or signaling NaN operand, and `(+-inf) - (+-inf)` of equal sign, to `emu::kNan` (`0x7FFFFFFFu`).
 *   - Preserves IEEE-754 RNE signed-zero rules (`(-0.0f) - (+0.0f) == -0.0f`; all other zero/equal cancellations `+0.0f`).
 *   - Protects the subtraction step and call boundary for already-evaluated binary32 `float` operands (`a`, `b`):
 *     64-bit integer significand alignment (32 guard/round/sticky bits) keeps the subtraction step itself round-to-nearest-even
 *     regardless of host `fesetround` rounding modes or host FTZ/DAZ state, and prevents FMA contraction across `__fsub_rn`.
 *   - Caller operand expressions evaluated before entry (such as plain `a * b` instead of `emu::mul_rn` / `__fmul_rn`) can
 *     still follow the caller's host rounding mode, host FTZ/DAZ state, and compiler contraction flags.
 *   - Assumes IEEE-754 binary32 `float`, `FLT_EVAL_METHOD == 0` (checked in `emu/arith.h`), and no `-ffast-math`.
 */
#ifndef SPARKPLUG_EMU_FSUB_RN_H
#define SPARKPLUG_EMU_FSUB_RN_H

#include <stdint.h>

#include "arith.h"

namespace emu {

inline float sub_rn(float a, float b) {
  uint32_t ua = bits<uint32_t>(a);
  uint32_t ub = bits<uint32_t>(b) ^ 0x80000000u; /* a - b == a + (-b) on non-NaN bit patterns */
  uint32_t aa = ua & 0x7FFFFFFFu;
  uint32_t ab = ub & 0x7FFFFFFFu;

  /* 1. Quiet or signaling NaN in either operand -> canonical quiet NaN. */
  if (aa > 0x7F800000u || ab > 0x7F800000u) return bits<float>(kNan);

  /* 2. Infinities: opposite-sign infinities in a + (-b) produce canonical NaN; otherwise keep infinity. */
  if (aa == 0x7F800000u || ab == 0x7F800000u) {
    if (aa == 0x7F800000u && ab == 0x7F800000u && ((ua ^ ub) >> 31) != 0u) return bits<float>(kNan);
    return bits<float>(aa == 0x7F800000u ? ua : ub);
  }

  /* 3. Zeros and exact equal-magnitude cancellation under RNE. */
  if (aa == 0u && ab == 0u) return bits<float>(ua & ub); /* -0.0f only when a == -0.0f and b == +0.0f */
  if (aa == 0u) return bits<float>(ub);
  if (ab == 0u) return bits<float>(ua);
  if (aa == ab && ((ua ^ ub) >> 31) != 0u) return bits<float>(0x00000000u);

  /* 4. Order by magnitude so aa >= ab; result sign is unambiguously ua's sign bit. */
  if (aa < ab) {
    const uint32_t tu = ua;
    ua = ub;
    ub = tu;
    const uint32_t ta = aa;
    aa = ab;
    ab = ta;
  }

  const uint32_t sign = ua & 0x80000000u;
  const uint32_t ea_raw = aa >> 23;
  const uint32_t eb_raw = ab >> 23;
  uint32_t ea = ea_raw ? ea_raw : 1u;
  const uint32_t eb = eb_raw ? eb_raw : 1u;

  /* 24-bit significands placed at bits 55..32, leaving 32 exact fractional/sticky bits in 31..0. */
  const uint64_t ma = (uint64_t)(ea_raw ? ((aa & 0x7FFFFFu) | 0x800000u) : (aa & 0x7FFFFFu)) << 32;
  uint64_t mb = (uint64_t)(eb_raw ? ((ab & 0x7FFFFFu) | 0x800000u) : (ab & 0x7FFFFFu)) << 32;

  const uint32_t diff = ea - eb;
  if (diff >= 56u) {
    mb = mb ? 1ull : 0ull;
  } else if (diff > 0u) {
    const uint64_t sticky = (mb & ((1ull << diff) - 1ull)) ? 1ull : 0ull;
    mb = (mb >> diff) | sticky;
  }

  uint64_t m;
  if (((ua ^ ub) >> 31) == 0u) {
    m = ma + mb;
    if (m >= (1ull << 56)) {
      m = (m >> 1) | (m & 1ull);
      ea += 1u;
    }
  } else {
    m = ma - mb;
    while (m < (1ull << 55) && ea > 1u) {
      m <<= 1;
      ea -= 1u;
    }
  }

  if (ea >= 255u) return bits<float>(sign | 0x7F800000u);

  /* Round to nearest, ties to even at bit 32 (halfway bit 31). */
  constexpr uint64_t kHalf = 1ull << 31;
  const uint64_t rem = m & 0xFFFFFFFFull;
  const uint32_t round_up = (rem > kHalf || (rem == kHalf && ((m >> 32) & 1ull) != 0ull)) ? 1u : 0u;
  const uint32_t sig = (uint32_t)(m >> 32) + round_up;
  const uint32_t exp_and_mant = ((ea - 1u) << 23) + sig;
  if (exp_and_mant >= 0x7F800000u) return bits<float>(sign | 0x7F800000u);
  return bits<float>(sign | exp_and_mant);
}

}  // namespace emu

#ifndef SPARKPLUG_EMU_FSUB_RN_INTRINSIC_DEFINED
#define SPARKPLUG_EMU_FSUB_RN_INTRINSIC_DEFINED
static inline float __fsub_rn(float a, float b) { return emu::sub_rn(a, b); }
#endif

#endif /* SPARKPLUG_EMU_FSUB_RN_H */
