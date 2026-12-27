/* fdiv_rn.h: Exact-once IEEE-754 binary32 round-to-nearest-even division (`div.rn.f32` / `__fdiv_rn`)
 * for the Sparkplug CUDA Functional Emulator.
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Pure integer bit-level implementation and scope boundaries:
 *   - Preserves subnormal inputs and gradual underflow (PTX `div.rn.f32` without `.ftz`).
 *   - Canonicalizes any quiet or signaling NaN operand, `(+-0.0f) / (+-0.0f)`, and `(+-inf) / (+-inf)`
 *     to `emu::kNan` (`0x7FFFFFFFu`).
 *   - Preserves IEEE-754 signed-zero and signed-infinity rules (`non-zero / +-0.0f -> +-inf`,
 *     `+-inf / finite -> +-inf`, `+-0.0f / non-zero -> +-0.0f`, `finite / +-inf -> +-0.0f` with XOR sign).
 *   - Protects the division step and call boundary for already-evaluated binary32 `float` operands (`a`, `b`):
 *     64-bit integer significand division with exact remainder sticky bit keeps the division step itself
 *     round-to-nearest-even regardless of host `fesetround` rounding modes or host FTZ/DAZ state, and prevents
 *     reciprocal multiplication (`a * (1.0f / b)`) or FMA contraction across `__fdiv_rn`.
 *   - Caller operand expressions evaluated before entry (such as plain `x * y` or `x + y` instead of
 *     `__fmul_rn` / `__fadd_rn`) can still follow host rounding modes, host FTZ/DAZ state, and compiler options.
 *   - Assumes IEEE-754 binary32 `float`, `FLT_EVAL_METHOD == 0` (checked in `emu/arith.h`), and no `-ffast-math`.
 */
#ifndef SPARKPLUG_EMU_FDIV_RN_H
#define SPARKPLUG_EMU_FDIV_RN_H

#include <stdint.h>

#include "arith.h"

namespace emu {

inline float div_rn(float a, float b) {
  const uint32_t ua = bits<uint32_t>(a);
  const uint32_t ub = bits<uint32_t>(b);
  const uint32_t sign = (ua ^ ub) & 0x80000000u;
  const uint32_t aa = ua & 0x7FFFFFFFu;
  const uint32_t ab = ub & 0x7FFFFFFFu;

  /* 1. Quiet or signaling NaN in either operand -> canonical quiet NaN. */
  if (aa > 0x7F800000u || ab > 0x7F800000u) return bits<float>(kNan);

  /* 2. Indeterminate forms: 0 / 0 and inf / inf -> canonical quiet NaN. */
  if ((aa == 0u && ab == 0u) || (aa == 0x7F800000u && ab == 0x7F800000u)) return bits<float>(kNan);

  /* 3. Signed infinities: non-zero / 0 and inf / finite -> signed infinity. */
  if (ab == 0u || aa == 0x7F800000u) return bits<float>(sign | 0x7F800000u);

  /* 4. Signed zeros: 0 / non-zero and finite / inf -> signed zero. */
  if (aa == 0u || ab == 0x7F800000u) return bits<float>(sign);

  /* 5. Normalize finite non-zero significands into [2^23, 2^24 - 1]. */
  const uint32_t ea_raw = aa >> 23;
  const uint32_t eb_raw = ab >> 23;
  int32_t ea;
  uint32_t ma;
  if (ea_raw != 0u) {
    ea = (int32_t)ea_raw - 127;
    ma = (aa & 0x7FFFFFu) | 0x800000u;
  } else {
    const int sh = __builtin_clz(aa) - 8;
    ea = -126 - sh;
    ma = aa << sh;
  }

  int32_t eb;
  uint32_t mb;
  if (eb_raw != 0u) {
    eb = (int32_t)eb_raw - 127;
    mb = (ab & 0x7FFFFFu) | 0x800000u;
  } else {
    const int sh = __builtin_clz(ab) - 8;
    eb = -126 - sh;
    mb = ab << sh;
  }

  /* 6. Scaled integer division with normalized quotient significand in [1, 2). */
  int32_t eq = ea - eb;
  uint64_t num = (uint64_t)ma << 25;
  if (ma < mb) {
    num <<= 1;
    eq -= 1;
  }

  if (eq > 127) return bits<float>(sign | 0x7F800000u);

  const uint64_t q = num / (uint64_t)mb;
  const uint64_t rem = num % (uint64_t)mb;
  /* q lies in [2^25, 2^26 - 1]; append sticky remainder bit so ULP is bit 3 and halfway is 4. */
  uint64_t qs = (q << 1) | (rem ? 1ull : 0ull);

  int32_t biased = eq + 127;
  if (biased <= 0) {
    const uint32_t rshift = (uint32_t)(1 - biased);
    if (rshift >= 30u) {
      qs = qs ? 1ull : 0ull;
    } else {
      const uint64_t lost = qs & ((1ull << rshift) - 1ull);
      qs = (qs >> rshift) | (lost ? 1ull : 0ull);
    }
    biased = 1;
  }

  const uint64_t r3 = qs & 7ull;
  const uint32_t round_up = (r3 > 4ull || (r3 == 4ull && ((qs >> 3) & 1ull) != 0ull)) ? 1u : 0u;
  const uint32_t sig = (uint32_t)(qs >> 3) + round_up;
  const uint32_t exp_and_mant = ((uint32_t)(biased - 1) << 23) + sig;
  if (exp_and_mant >= 0x7F800000u) return bits<float>(sign | 0x7F800000u);
  return bits<float>(sign | exp_and_mant);
}

}  // namespace emu

#ifndef SPARKPLUG_EMU_FDIV_RN_INTRINSIC_DEFINED
#define SPARKPLUG_EMU_FDIV_RN_INTRINSIC_DEFINED
static inline float __fdiv_rn(float a, float b) { return emu::div_rn(a, b); }
#endif

#endif /* SPARKPLUG_EMU_FDIV_RN_H */
