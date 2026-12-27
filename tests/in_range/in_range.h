// SPDX-License-Identifier: Apache-2.0
// rcp_in_range and sqrt_in_range of Sparkplug's common.cuh, where the PTX ISA leaves them one answer. For the tests here only.
//
// PTX ISA 9.5 does not say what rcp.approx.ftz.f32 and rsqrt.approx.ftz.f32 give, only how far off it may be: "The maximum ulp
// error is 1" (9.7.3.13) and "The maximum relative error [...] is 2^-22.9" (9.7.3.16). The helpers correct that result with
// IEEE operations. So each call here runs the helper's own text once for every result the ISA allows. If all runs end in the
// same bits, those are the answer on any device that keeps to the ISA. If not, or outside the helper's published range, the
// process stops. No result of either instruction is chosen, computed or assumed.
#ifndef TESTS_IN_RANGE_H
#define TESTS_IN_RANGE_H

#include <math.h>
#include <stdint.h>
#include <string.h>

namespace in_range {

inline uint32_t bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
inline float number(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

struct Allowed { float r[8]; int n; };  // what the instruction may give

inline bool covered(float y) { return y >= 0x1p-60f && y <= 0x1p100f; }  // the published range, false for a NaN

// 1 / y for |y| in the range. The error may be meant against 1 / y or against its nearest float: both are let in.
inline Allowed rcp_allowed(float y) {
  int e;
  const uint32_t Y = (uint32_t)ldexpf(frexpf(fabsf(y), &e), 24);  // |y| = Y * 2^(e - 24), Y of 24 bits
  const uint64_t one = 1ull << 47;
  uint64_t q = one / Y;
  if (2u * (one % Y) > Y) q++;                                    // the nearest: a tie cannot occur
  const uint32_t nearest = bits(ldexpf((float)q, -23 - e)), below = Y == 1u << 23 ? 2u : 1u;  // under a power of two ulps halve
  Allowed a = {{}, 0};
  for (uint32_t u = nearest - below; u <= nearest + 1u; u++) a.r[a.n++] = copysignf(number(u), y);
  return a;
}

// 1 / sqrt(y) for y in the range: every float r with (1 - E)^2 <= r^2 y <= (1 + E)^2, in integers.
inline Allowed rsqrt_allowed(float y) {
  int e;
  uint64_t Y = (uint64_t)ldexpf(frexpf(y, &e), 24);
  e -= 1;                                                         // y = Y / 2^23 * 2^e
  if (e & 1) Y *= 2, e -= 1;                                      // e even: Y / 2^23 from 1 to 4, r * 2^(e / 2) from 1/2 to 1
  typedef unsigned __int128 Wide;
  const Wide one = (Wide)1 << 75, E = 147303423051ull;            // E / 2^60 is 2^-22.9, rounded up
  const Wide low = one - (E << 16), high = one + (E << 16) + ((E * E) >> 45) + 1u;  // rounded outwards
  auto square = [&](uint32_t u) { const Wide R = (Wide)ldexpf(number(u), 26); return R * R * Y; };
  uint32_t lo = bits(0.5f) - 16u, hi = bits(1.0f) + 16u;
  while (lo < hi) {                                               // the first float that is not too small
    const uint32_t mid = lo + (hi - lo) / 2u;
    if (square(mid) < low) lo = mid + 1u; else hi = mid;
  }
  Allowed a = {{}, 0};
  for (; square(lo) <= high; lo++) a.r[a.n++] = ldexpf(number(lo), -e / 2);
  return a;
}

// What the instruction gives in the run under way. Without one, it is an instruction the emulator does not have.
inline const float*& given() { static const float* r = nullptr; return r; }
inline float approx() { if (!given()) emu::no_instruction(); return *given(); }

#include "in_range_source.h"  // check.py: source::rcp_in_range and source::sqrt_in_range, as in common.cuh

// Whether all the results lead to one answer.
template <float (*helper)(float)>
inline bool determined(float y, const Allowed& a, float* answer) {
  bool same = a.n > 0;
  for (int i = 0; i < a.n; i++) {
    given() = &a.r[i];
    const float z = helper(y);
    if (i == 0) *answer = z;
    same = same && bits(z) == bits(*answer);
  }
  given() = nullptr;
  return same;
}

inline float rcp_in_range(float y) {
  float z;
  if (!covered(fabsf(y))) emu::stop("rcp_in_range outside its range");
  if (!determined<source::rcp_in_range>(y, rcp_allowed(y), &z)) emu::stop("rcp_in_range where the ISA leaves more than one answer");
  return z;
}
inline float sqrt_in_range(float y) {
  float z;
  if (!covered(y)) emu::stop("sqrt_in_range outside its range");
  if (!determined<source::sqrt_in_range>(y, rsqrt_allowed(y), &z)) emu::stop("sqrt_in_range where the ISA leaves more than one answer");
  return z;
}

}  // namespace in_range

#endif
