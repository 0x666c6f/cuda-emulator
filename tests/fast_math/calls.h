// SPDX-License-Identifier: Apache-2.0
// The FP32 functions, called once each, and their inputs: the fast ones, with ACCURATE those of <math.h> for one number,
// with SEVERAL those with more operands or results, with BESSEL the Bessel functions, and with ACCURATE_13_5 those of ACCURATE that CUDA 13.5 computes in another way. The same text is compiled against the emulator and, in device.cu, by nvcc for the GPU.
#pragma once
#include <stdint.h>
#include <string.h>
#ifdef __CUDACC__
#define BOTH __host__ __device__
#else
#define BOTH
#endif

// X(name, value) with x, y, z, w and n the operands, and s, c and k two floats and an int to write to. A function with two results is there twice.
#if defined(ACCURATE)
#define FUNCTIONS(X) \
  X(sinf, sinf(x)) X(cosf, cosf(x)) X(tanf, tanf(x)) X(sinpif, sinpif(x)) X(cospif, cospif(x)) X(expf, expf(x)) X(exp2f, exp2f(x)) \
  X(exp10f, exp10f(x)) X(expm1f, expm1f(x)) X(sinhf, sinhf(x)) X(coshf, coshf(x)) X(tanhf, tanhf(x)) X(logf, logf(x)) X(log2f, log2f(x)) \
  X(log10f, log10f(x)) X(log1pf, log1pf(x)) X(logbf, logbf(x)) X(asinhf, asinhf(x)) X(acoshf, acoshf(x)) X(atanhf, atanhf(x)) \
  X(asinf, asinf(x)) X(acosf, acosf(x)) X(atanf, atanf(x)) X(rsqrtf, rsqrtf(x)) X(cbrtf, cbrtf(x)) X(rcbrtf, rcbrtf(x)) X(erff, erff(x)) \
  X(erfcf, erfcf(x)) X(erfcxf, erfcxf(x)) X(normcdff, normcdff(x)) X(erfinvf, erfinvf(x)) X(erfcinvf, erfcinvf(x)) \
  X(normcdfinvf, normcdfinvf(x)) X(lgammaf, lgammaf(x)) X(tgammaf, tgammaf(x)) X(sqrtf, sqrtf(x)) X(floorf, floorf(x)) X(ceilf, ceilf(x)) \
  X(truncf, truncf(x)) X(rintf, rintf(x)) X(nearbyintf, nearbyintf(x)) X(roundf, roundf(x))
constexpr int kPair = -1;
#elif defined(ACCURATE_13_5)
#define FUNCTIONS(X) X(expm1f, expm1f(x)) X(erff, erff(x))
constexpr int kPair = -1;
#elif defined(BESSEL)
#define FUNCTIONS(X) \
  X(j0f, j0f(x)) X(j1f, j1f(x)) X(y0f, y0f(x)) X(y1f, y1f(x)) X(cyl_bessel_i0f, cyl_bessel_i0f(x)) X(cyl_bessel_i1f, cyl_bessel_i1f(x))
constexpr int kPair = -1;
#elif defined(SEVERAL)
#define FUNCTIONS(X) \
  X(powf, powf(x, y)) X(atan2f, atan2f(x, y)) X(fmodf, fmodf(x, y)) X(remainderf, remainderf(x, y)) X(remquof, remquof(x, y, &k)) \
  X(remquof_quo, (s = remquof(x, y, &k), float(k))) X(hypotf, hypotf(x, y)) X(rhypotf, rhypotf(x, y)) X(norm3df, norm3df(x, y, z)) \
  X(rnorm3df, rnorm3df(x, y, z)) X(norm4df, norm4df(x, y, z, w)) X(rnorm4df, rnorm4df(x, y, z, w)) X(fmaf, fmaf(x, y, z)) \
  X(fdimf, fdimf(x, y)) X(fmaxf, fmaxf(x, y)) X(fminf, fminf(x, y)) X(copysignf, copysignf(x, y)) X(nextafterf, nextafterf(x, y)) \
  X(ldexpf, ldexpf(x, n)) X(scalbnf, scalbnf(x, n)) X(scalblnf, scalblnf(x, long(n))) X(frexpf, frexpf(x, &k)) \
  X(frexpf_exp, (s = frexpf(x, &k), float(k))) X(modff, modff(x, &s)) X(modff_whole, (c = modff(x, &s), s)) \
  X(sincosf_sin, (sincosf(x, &s, &c), s)) X(sincosf_cos, (sincosf(x, &s, &c), c)) X(sincospif_sin, (sincospif(x, &s, &c), s)) \
  X(sincospif_cos, (sincospif(x, &s, &c), c))
constexpr int kOneOperand = 21;  // from frexpf on
#else
#define FUNCTIONS(X)                                                                                                    \
  X(__sinf, __sinf(x)) X(__cosf, __cosf(x)) X(__tanf, __tanf(x)) X(__sincosf_sin, (__sincosf(x, &s, &c), s))            \
  X(__sincosf_cos, (__sincosf(x, &s, &c), c)) X(__expf, __expf(x)) X(__exp10f, __exp10f(x)) X(__logf, __logf(x))        \
  X(__log2f, __log2f(x)) X(__log10f, __log10f(x)) X(__tanhf, __tanhf(x)) X(__powf, __powf(x, y))
constexpr int kPair = 11;  // __powf
#endif

constexpr uint32_t kSample = 1u << 20;
struct Words {
  uint32_t x, y, z, w;
  int n;
};
#ifdef SEVERAL
BOTH inline uint32_t mixed(uint64_t v) {
  v += 0x9E3779B97F4A7C15ull;
  v = (v ^ v >> 30) * 0xBF58476D1CE4E5B9ull;
  v = (v ^ v >> 27) * 0x94D049BB133111EBull;
  return uint32_t(v ^ v >> 31);
}
// One operand from random words r and s, of a kind that may lie near another operand
BOTH inline uint32_t pick(uint32_t r, uint32_t s, uint32_t other, uint32_t kind) {
  const uint32_t edge[] = {0, 1, 0x007FFFFF, 0x00800000, 0x3F000000, 0x3F7FFFFF, 0x3F800000, 0x3F800001, 0x40000000, 0x40400000, 0x4B000000, 0x4B800000, 0x7F7FFFFF, 0x7F800000, 0x7FC00000, 0x3FC00000};
  const float whole = float(int(r % 4097u) - 2048);
  uint32_t word;
  switch (kind & 7u) {
    case 0: return r;
    case 1: return edge[r & 15u] | (r & 16u) << 27;
    case 2: return (other & 0x7F800000u) + (r & 0x807FFFFFu);                               // the other's exponent
    case 3: return other + (r & 15u) - 7u;                                                  // its neighbors
    case 4: return (r & 0x81FFFFFFu) + 0x3F000000u - (s & 1u ? 0x00800000u : 0u);           // near 1
    case 5: memcpy(&word, &whole, 4); return word;
    case 6: return (other & 0x7FFFFFFFu) + ((s % 48u - 24u) << 23) + (r & 0x807FFFFFu);     // up to 24 exponents away
    default: return (r & 0x80FFFFFFu) + 0x40000000u + ((s & 7u) << 23);
  }
}
BOTH inline Words every(uint32_t i, int f) {
  if (f >= kOneOperand) return {i, 0, 0, 0, 0};
  uint32_t r[5] = {};
  for (int k = 0; k < 5; ++k) r[k] = mixed(uint64_t(i) * 5u + k);
  const uint32_t m = r[4], x = pick(r[0], m >> 20, r[1], m % 3u ? 0u : 1u + (m >> 8) % 7u), y = pick(r[1], m >> 24, x, m >> 4), z = pick(r[2], m >> 16, y, m >> 12);
  return {x, y, z, pick(r[3], m >> 18, z, m >> 15), m & 1u ? int(r[1]) >> (m >> 27) : int(r[1] % 600u) - 300};
}
BOTH inline Words sample(uint32_t i, int f) { return f < kOneOperand ? every(i, f) : Words{i < 4608u ? (i / 9u << 23) + i % 9u - 4u : i * 4097u, 0, 0, 0, 0}; }
#else
// Every word for a function of one number. For __powf every pair of upper halves, each half written twice.
BOTH inline Words every(uint32_t i, int f) { return f == kPair ? Words{(i >> 16) * 0x10001u, (i & 0xFFFFu) * 0x10001u, 0, 0, 0} : Words{i, 0, 0, 0, 0}; }
// First the 9 words around each power of two of both signs, or 64 edges against each other. Then words all over the range; for __powf half of them near 1 with y up to 128.
BOTH inline Words sample(uint32_t i, int f) {
  if (f != kPair) return {i < 4608u ? (i / 9u << 23) + i % 9u - 4u : i * 4097u, 0, 0, 0, 0};
  const uint32_t edge[] = {0, 1, 0x007FFFFF, 0x00800000, 0x00800001, 0x33800000, 0x3EAAAAAB, 0x3F000000, 0x3F7FFFFF, 0x3F800000, 0x3F800001, 0x3FC00000, 0x40000000, 0x40400000, 0x40490FDB, 0x40800000,
                           0x41200000, 0x42FC0000, 0x42FE0000, 0x43000000, 0x43150000, 0x43160000, 0x4B7FFFFF, 0x4B800000, 0x4B800001, 0x501502F9, 0x7F000000, 0x7F7FFFFF, 0x7F800000, 0x7F800001, 0x7FC00000, 0x7FFFFFFF};
  if (i < 4096u) return {edge[i % 32u] | (i >> 5 & 1u) << 31, edge[i >> 6 & 31u] | (i >> 11) << 31, 0, 0, 0};
  const uint32_t a = i * 0x9E3779B1u, b = (a ^ a >> 15) * 0x85EBCA77u, d = b ^ b >> 13;
  return i & 1u ? Words{a ^ a >> 16, d, 0, 0, 0} : Words{0x3F000000u + (a >> 7), (d & 0x807FFFFFu) + 0x3F000000u + ((d >> 23 & 7u) << 23), 0, 0, 0};
}
#endif
