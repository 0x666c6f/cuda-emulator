#ifndef SPARKPLUG_TEST_E4M3_PACK_H
#define SPARKPLUG_TEST_E4M3_PACK_H

#include "cuda_emu.h"

// `cvt.rn.satfinite.e4m3x2.f32 t, hi, lo; cvt.u32.u16 r, t` of Sparkplug's fp8::pack_e4m3, for this test alone.
// PTX ISA 9.5, cvt: nearest even, magnitudes above 448 (an infinity too) to 448 with the sign, subnormals kept, the
// second operand in the low byte. A NaN gives a NaN, but the text does not say which of 0x7f and 0xff: that stops.
namespace k04_e4m3 {

inline uint32_t nearest_even(uint32_t m, uint32_t shift) {
  const uint32_t q = m >> shift, rest = m & ((1u << shift) - 1u), half = 1u << (shift - 1u);
  return q + (rest > half || (rest == half && (q & 1u)));
}

inline uint32_t code(float x) {
  const uint32_t u = __float_as_uint(x), sign = (u >> 24) & 0x80u, a = u & 0x7FFFFFFFu, e = a >> 23;
  if (a > 0x7F800000u) emu::stop("a NaN to E4M3, whose sign PTX leaves open");
  if (a >= 0x43E00000u) return sign | 0x7Eu;                          // 448 and above
  if (e >= 121u) return sign | nearest_even(a - (120u << 23), 20u);   // 2^-6 and above: a carry moves the exponent
  if (e < 117u) return sign;                                          // below 2^-10, half of the smallest code
  return sign | nearest_even((a & 0x7FFFFFu) | 0x800000u, 141u - e);  // steps of 2^-9; 8 of them are code 8, 2^-6
}

inline uint32_t pack(float lo, float hi) { return code(lo) | (code(hi) << 8); }

}  // namespace k04_e4m3
#endif
