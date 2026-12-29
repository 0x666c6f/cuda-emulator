// SPDX-License-Identifier: Apache-2.0
// CUDA's fast FP32 functions under their own names: __sinf, __cosf, __tanf, __sincosf, __expf, __exp10f, __logf, __log2f, __log10f, __powf and __tanhf, with the
// bits of a GB10. A file has them when it includes this header. Outside API 1.
//
// nvcc makes one or two instructions of the approximate unit (approx_unit.h) and a multiplication of each. By default subnormals stay, for which ptxas scales the
// operands around the unit. Define CUDA_EMU_FTZ before the include for what `nvcc -ftz=true` (also a part of -use_fast_math) makes of these eleven functions.
//
// glibc declares functions of the same names, which are others and which its library does not export. The ones here have linker names of their own, one
// for each mode, so neither the library nor a file of the other mode can take their place.
#ifndef CUDA_EMULATOR_FAST_MATH_H
#define CUDA_EMULATOR_FAST_MATH_H

#include <math.h>

#include "approx_unit.h"
#include "arith.h"

namespace emu {
namespace fast_math {

inline float f(uint32_t w) { return bits<float>(w); }
inline uint32_t w(float v) { return bits<uint32_t>(v); }
inline bool small(float v) { return (w(v) & 0x7FFFFFFFu) < 0x00800000u; }
inline float flush(float v) { return small(v) ? f(w(v) & 0x80000000u) : v; }

// A GB10 decides with an unbounded exponent whether a result is subnormal. One that rounds up to 2^-126 from far enough below is therefore 0 as well:
// `again` gives the same result times 2^24.
template <class Again> inline float flush_result(float v, Again again) {
  return (w(v) & 0x7FFFFFFFu) == 0x00800000u && ::fabsf(again()) < 0x1p-102f ? f(w(v) & 0x80000000u) : flush(v);
}
template <bool FTZ> inline float mul(float a, float b) {
  if (!FTZ) return mul_rn(a, b);
  a = flush(a), b = flush(b);
  return flush_result(mul_rn(a, b), [=] { return ::fabsf(a) < ::fabsf(b) ? mul_rn(a * 0x1p24f, b) : mul_rn(a, b * 0x1p24f); });
}
// ex2.approx.f32 and lg2.approx.f32
template <bool FTZ> inline float ex2(float x) {
  if (FTZ || !(x < -126.0f)) return f(approx_unit::ex2(w(x)));
  const float root = f(approx_unit::ex2(w(mul_rn(x, 0.5f))));
  return mul_rn(root, root);
}
template <bool FTZ> inline float lg2(float x) {
  if (FTZ || !small(x)) return f(approx_unit::lg2(w(x)));
  return add_rn(f(approx_unit::lg2(w(mul_rn(x, 0x1p24f)))), -24.0f);
}

#ifdef CUDA_EMU_FTZ
constexpr bool kFtz = true;
#define CUDA_EMU_FAST_NAME(name) __asm__("cuda_emu_ftz" #name)
#else
constexpr bool kFtz = false;
#define CUDA_EMU_FAST_NAME(name) __asm__("cuda_emu" #name)
#endif

}  // namespace fast_math
}  // namespace emu

#define CUDA_EMU_FAST(R, name, args, e)                    \
  inline R name args noexcept CUDA_EMU_FAST_NAME(name);    \
  inline R name args noexcept {                            \
    using namespace emu::fast_math;                        \
    e;                                                     \
  }
extern "C" {
CUDA_EMU_FAST(float, __sinf, (float x), return f(emu::approx_unit::sin(w(x))))
CUDA_EMU_FAST(float, __cosf, (float x), return f(emu::approx_unit::cos(w(x))))
CUDA_EMU_FAST(void, __sincosf, (float x, float* sptr, float* cptr), *sptr = __sinf(x); *cptr = __cosf(x))
// The cosine is 0 or at least 2^-40, so its reciprocal needs no scaling.
CUDA_EMU_FAST(float, __tanf, (float x), return mul<kFtz>(__sinf(x), f(emu::approx_unit::rcp(w(__cosf(x))))))
CUDA_EMU_FAST(float, __expf, (float x), return ex2<kFtz>(mul<kFtz>(x, 0x1.715476p+0f)))
CUDA_EMU_FAST(float, __exp10f, (float x), return ex2<kFtz>(mul<kFtz>(x, 0x1.a934fp+1f)))
CUDA_EMU_FAST(float, __log2f, (float x), return lg2<kFtz>(x))
CUDA_EMU_FAST(float, __logf, (float x), return mul<kFtz>(lg2<kFtz>(x), 0x1.62e43p-1f))
CUDA_EMU_FAST(float, __log10f, (float x), return mul<kFtz>(lg2<kFtz>(x), 0x1.344136p-2f))
CUDA_EMU_FAST(float, __powf, (float x, float y), return ex2<kFtz>(mul<kFtz>(y, lg2<kFtz>(x))))
CUDA_EMU_FAST(float, __tanhf, (float x), return f(emu::approx_unit::tanh(w(x))))
}
#undef CUDA_EMU_FAST
#undef CUDA_EMU_FAST_NAME

#endif

// Outside the include guard: a switch that comes too late would change nothing without a word.
#if defined(CUDA_EMU_FTZ)
static_assert(emu::fast_math::kFtz, "define CUDA_EMU_FTZ before the first include of fast_math.h");
#endif
