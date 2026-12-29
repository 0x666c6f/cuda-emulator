// SPDX-License-Identifier: Apache-2.0
// Included by half.h and include/cuda_bf16.h, once for each type: the functions that have the same name for FP16 and BF16.
// CUDA_EMU_T is the number, CUDA_EMU_T2 the pair and CUDA_EMU_F the format. CUDA_EMU_FN is of half.h.
CUDA_EMU_FN(CUDA_EMU_T2, __lowhigh2highlow, (CUDA_EMU_T2 a), (CUDA_EMU_T2{a.y, a.x}))
CUDA_EMU_FN(float, __low2float, (CUDA_EMU_T2 a), wide(a.x))
CUDA_EMU_FN(float, __high2float, (CUDA_EMU_T2 a), wide(a.y))

// For one number, and for each half of a pair: name, name of the pair's
#define CUDA_EMU_ONE(f, f2, e) \
  CUDA_EMU_FN(CUDA_EMU_T, f, (CUDA_EMU_T a), e) \
  CUDA_EMU_FN(CUDA_EMU_T2, f2, (CUDA_EMU_T2 a), (CUDA_EMU_T2{f(a.x), f(a.y)}))
#define CUDA_EMU_TWO(f, f2, e) \
  CUDA_EMU_FN(CUDA_EMU_T, f, (CUDA_EMU_T a, CUDA_EMU_T b), e) \
  CUDA_EMU_FN(CUDA_EMU_T2, f2, (CUDA_EMU_T2 a, CUDA_EMU_T2 b), (CUDA_EMU_T2{f(a.x, b.x), f(a.y, b.y)}))
#define CUDA_EMU_THREE(f, f2, e) \
  CUDA_EMU_FN(CUDA_EMU_T, f, (CUDA_EMU_T a, CUDA_EMU_T b, CUDA_EMU_T c), e) \
  CUDA_EMU_FN(CUDA_EMU_T2, f2, (CUDA_EMU_T2 a, CUDA_EMU_T2 b, CUDA_EMU_T2 c), (CUDA_EMU_T2{f(a.x, b.x, c.x), f(a.y, b.y, c.y)}))
CUDA_EMU_ONE(htrunc, h2trunc, whole<rz>(a))
CUDA_EMU_ONE(hceil, h2ceil, whole<ru>(a))
CUDA_EMU_ONE(hfloor, h2floor, whole<rd>(a))
CUDA_EMU_ONE(hrint, h2rint, whole<rn>(a))
CUDA_EMU_ONE(__hneg, __hneg2, quiet(emu::of_word<CUDA_EMU_T>(uint16_t(a.code ^ 0x8000))))
CUDA_EMU_ONE(__habs, __habs2, quiet(emu::of_word<CUDA_EMU_T>(uint16_t(a.code & 0x7FFF))))
CUDA_EMU_ONE(hsqrt, h2sqrt, (emu::rounding::sqrt<CUDA_EMU_F, rn>(a)))
CUDA_EMU_ONE(hrsqrt, h2rsqrt, settled<CUDA_EMU_T>(1.0 / ::sqrt(double(wide(a)))))
CUDA_EMU_ONE(hrcp, h2rcp, (emu::rounding::div<CUDA_EMU_F, rn>(emu::of_word<CUDA_EMU_T>(unity<CUDA_EMU_F>), a)))
CUDA_EMU_ONE(hlog, h2log, settled<CUDA_EMU_T>(::log(double(wide(a)))))
CUDA_EMU_ONE(hlog2, h2log2, settled<CUDA_EMU_T>(::log2(double(wide(a)))))
CUDA_EMU_ONE(hlog10, h2log10, settled<CUDA_EMU_T>(::log10(double(wide(a)))))
CUDA_EMU_ONE(hexp, h2exp, settled<CUDA_EMU_T>(::exp(double(wide(a)))))
CUDA_EMU_ONE(hexp2, h2exp2, settled<CUDA_EMU_T>(::exp2(double(wide(a)))))
CUDA_EMU_ONE(hexp10, h2exp10, settled<CUDA_EMU_T>(::pow(10.0, double(wide(a)))))
CUDA_EMU_ONE(hsin, h2sin, settled<CUDA_EMU_T>(::sin(double(wide(a)))))
CUDA_EMU_ONE(hcos, h2cos, settled<CUDA_EMU_T>(::cos(double(wide(a)))))
CUDA_EMU_ONE(htanh, h2tanh, settled<CUDA_EMU_T>(::tanh(double(wide(a)))))
CUDA_EMU_ONE(htanh_approx, h2tanh_approx, emu::of_word<CUDA_EMU_T>(CUDA_EMU_F::M == 10 ? emu::tanh_approx_f16(a.code) : emu::tanh_approx_bf16(a.code)))
CUDA_EMU_TWO(__hdiv, __h2div, (emu::rounding::div<CUDA_EMU_F, rn>(a, b)))
CUDA_EMU_TWO(__hadd, __hadd2, (emu::rounding::add<CUDA_EMU_F, rn>(a, b)))
CUDA_EMU_TWO(__hsub, __hsub2, (emu::rounding::sub<CUDA_EMU_F, rn>(a, b)))
CUDA_EMU_TWO(__hmul, __hmul2, (emu::rounding::mul<CUDA_EMU_F, rn>(a, b)))
CUDA_EMU_TWO(__hadd_rn, __hadd2_rn, __hadd(a, b))
CUDA_EMU_TWO(__hsub_rn, __hsub2_rn, __hsub(a, b))
CUDA_EMU_TWO(__hmul_rn, __hmul2_rn, __hmul(a, b))
CUDA_EMU_TWO(__hadd_sat, __hadd2_sat, unit(__hadd(a, b)))
CUDA_EMU_TWO(__hsub_sat, __hsub2_sat, unit(__hsub(a, b)))
CUDA_EMU_TWO(__hmul_sat, __hmul2_sat, unit(__hmul(a, b)))
CUDA_EMU_TWO(__hmax, __hmax2, larger(a, b))
CUDA_EMU_TWO(__hmin, __hmin2, smaller(a, b))
CUDA_EMU_TWO(__hmax_nan, __hmax2_nan, either(a, b, larger(a, b)))
CUDA_EMU_TWO(__hmin_nan, __hmin2_nan, either(a, b, smaller(a, b)))
CUDA_EMU_THREE(__hfma, __hfma2, fma(a, b, c))
CUDA_EMU_THREE(__hfma_sat, __hfma2_sat, unit(fma(a, b, c)))
CUDA_EMU_THREE(__hfma_relu, __hfma2_relu, __hmax_nan(fma(a, b, c), emu::of_word<CUDA_EMU_T>(0)))
// a times b plus c as complex numbers, x the real part, with four roundings
CUDA_EMU_FN(CUDA_EMU_T2, __hcmadd, (CUDA_EMU_T2 a, CUDA_EMU_T2 b, CUDA_EMU_T2 c),
            (CUDA_EMU_T2{fma(__hneg(a.y), b.y, fma(a.x, b.x, c.x)), fma(a.y, b.x, fma(a.x, b.y, c.y))}))

// Comparisons: a bool; for each half 1 or 0; for each half all bits or none; and whether both halves are true. With a u at the end a NaN makes it true.
CUDA_EMU_FN(bool, __hisnan, (CUDA_EMU_T a), nan(a))
CUDA_EMU_FN(CUDA_EMU_T2, __hisnan2, (CUDA_EMU_T2 a), ones<CUDA_EMU_F>(mask(nan(a.x), nan(a.y))))
CUDA_EMU_FN(int, __hisinf, (CUDA_EMU_T a), (a.code & 0x7FFF) != infinity<CUDA_EMU_F> ? 0 : a.code >> 15 ? -1 : 1)
#define CUDA_EMU_COMPARED(f, e) \
  CUDA_EMU_FN(bool, __h##f, (CUDA_EMU_T a, CUDA_EMU_T b), e) \
  CUDA_EMU_FN(unsigned int, __h##f##2_mask, (CUDA_EMU_T2 a, CUDA_EMU_T2 b), mask(__h##f(a.x, b.x), __h##f(a.y, b.y))) \
  CUDA_EMU_FN(CUDA_EMU_T2, __h##f##2, (CUDA_EMU_T2 a, CUDA_EMU_T2 b), ones<CUDA_EMU_F>(__h##f##2_mask(a, b))) \
  CUDA_EMU_FN(bool, __hb##f##2, (CUDA_EMU_T2 a, CUDA_EMU_T2 b), __h##f##2_mask(a, b) == 0xFFFFFFFFu)
#define CUDA_EMU_COMPARE(f, op) \
  CUDA_EMU_COMPARED(f, !nan(a) && !nan(b) && wide(a) op wide(b)) \
  CUDA_EMU_COMPARED(f##u, nan(a) || nan(b) || wide(a) op wide(b))
CUDA_EMU_COMPARE(eq, ==)
CUDA_EMU_COMPARE(ne, !=)
CUDA_EMU_COMPARE(le, <=)
CUDA_EMU_COMPARE(ge, >=)
CUDA_EMU_COMPARE(lt, <)
CUDA_EMU_COMPARE(gt, >)

#undef CUDA_EMU_COMPARE
#undef CUDA_EMU_COMPARED
#undef CUDA_EMU_THREE
#undef CUDA_EMU_TWO
#undef CUDA_EMU_ONE

// The operators of cuda_fp16.h and cuda_bf16.h. Of a pair, == and the others ask for both halves.
#define CUDA_EMU_OPERATORS(T, n, one, div, eq, neu, lt, gt, le, ge) \
  static inline T operator+(const T& a, const T& b) { return __hadd##n(a, b); } \
  static inline T operator-(const T& a, const T& b) { return __hsub##n(a, b); } \
  static inline T operator*(const T& a, const T& b) { return __hmul##n(a, b); } \
  static inline T operator/(const T& a, const T& b) { return div(a, b); } \
  static inline T& operator/=(T& a, const T& b) { return a = a / b; } \
  static inline T& operator+=(T& a, const T& b) { return a = a + b; } \
  static inline T& operator-=(T& a, const T& b) { return a = a - b; } \
  static inline T& operator*=(T& a, const T& b) { return a = a * b; } \
  static inline T operator+(const T& a) { return a; } \
  static inline T operator-(const T& a) { return __hneg##n(a); } \
  static inline T& operator++(T& a) { return a += one; } \
  static inline T& operator--(T& a) { return a -= one; } \
  static inline T operator++(T& a, int) { const T old = a; a += one; return old; } \
  static inline T operator--(T& a, int) { const T old = a; a -= one; return old; } \
  static inline bool operator==(const T& a, const T& b) { return eq(a, b); } \
  static inline bool operator!=(const T& a, const T& b) { return neu(a, b); } \
  static inline bool operator<(const T& a, const T& b) { return lt(a, b); } \
  static inline bool operator>(const T& a, const T& b) { return gt(a, b); } \
  static inline bool operator<=(const T& a, const T& b) { return le(a, b); } \
  static inline bool operator>=(const T& a, const T& b) { return ge(a, b); }
CUDA_EMU_OPERATORS(CUDA_EMU_T, , (emu::of_word<CUDA_EMU_T>(emu::half_detail::unity<CUDA_EMU_F>)), __hdiv, __heq, __hneu, __hlt, __hgt, __hle, __hge)
CUDA_EMU_OPERATORS(CUDA_EMU_T2, 2, emu::half_detail::ones<CUDA_EMU_F>(0xFFFFFFFFu), __h2div, __hbeq2, __hbneu2, __hblt2, __hbgt2, __hble2, __hbge2)
#undef CUDA_EMU_OPERATORS
#ifdef CUDA_EMU_NVCC  // with nvcc.h, which has the shuffles of all other types
CUDA_EMU_SHUFFLES(CUDA_EMU_T)
CUDA_EMU_SHUFFLES(CUDA_EMU_T2)
#endif
#undef CUDA_EMU_T
#undef CUDA_EMU_T2
#undef CUDA_EMU_F
