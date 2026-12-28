/* Opt-in non-FTZ sqrt.rn.f32 and cvt.rn.{bf16,bf16x2}.f32.
 */
#ifndef CUDA_EMU_SQRT_BF16_RN_H
#define CUDA_EMU_SQRT_BF16_RN_H

#include "arith.h"

namespace emu {

inline float sqrt_rn(float x) {
  const uint32_t u = bits<uint32_t>(x);
  if (!(u & 0x7fffffffu) || u == 0x7f800000u) return x;  // both zeros and +infinity
  if (u > 0x7f800000u) return bits<float>(kNan);         // negatives and either sign of NaN

  // x = m * 2^(e-23). A positive subnormal needs at most 23 shifts.
  int e = int(u >> 23) - 127;
  uint32_t m = u & 0x7fffffu;
  if (e == -127) {
    e = -126;
    while (m < 0x800000u) {
      m <<= 1;
      --e;
    }
  } else {
    m |= 0x800000u;
  }
  if (e % 2 != 0) {
    m <<= 1;
    --e;
  }

  // The result is normal. Its significand in units of its last place
  // is sqrt(n), with n < 2^48. Find the largest r such that r*r <= n.
  const uint64_t n = uint64_t(m) << 23;
  uint32_t r = 0;
  for (uint32_t bit = 1u << 23; bit; bit >>= 1) {
    const uint32_t trial = r | bit;
    if (uint64_t(trial) * trial <= n) r = trial;
  }
  // (r + 1/2)^2 = r*r + r + 1/4. Integral n cannot lie on this tie.
  if (n - uint64_t(r) * r > r) ++r;
  return bits<float>((uint32_t(e / 2 + 126) << 23) + r);
}

inline uint16_t bf16_rn(float x) {
  const uint32_t u = bits<uint32_t>(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t(kNan >> 16);
  // An exact tie increments only an odd retained significand. Carry
  // naturally crosses the subnormal/normal and finite/infinite boundaries.
  return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// PTX operand order: first source in the high half, second in the low half.
inline uint32_t bf16x2_rn(float high, float low) {
  return (uint32_t(bf16_rn(high)) << 16) | bf16_rn(low);
}
}  // namespace emu

static inline float __fsqrt_rn(float x) { return emu::sqrt_rn(x); }
#endif
