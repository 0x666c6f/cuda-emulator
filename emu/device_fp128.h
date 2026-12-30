// SPDX-License-Identifier: Apache-2.0
// CUDA's functions of _Float128 and __float128 as functions of their words, so that the library does not need a compiler with these types. Programs include crt/device_fp128_functions.h.
#ifndef CUDA_EMULATOR_DEVICE_FP128_H
#define CUDA_EMULATOR_DEVICE_FP128_H

#include <stdint.h>

namespace emu {
namespace fp128 {
struct Words { uint64_t low, high; };
Words fp128_acos(Words x);
Words fp128_acosh(Words x);
Words fp128_add(Words x, Words y);
Words fp128_asin(Words x);
Words fp128_asinh(Words x);
Words fp128_atan(Words x);
Words fp128_atanh(Words x);
Words fp128_ceil(Words x);
Words fp128_copysign(Words x, Words y);
Words fp128_cos(Words x);
Words fp128_cosh(Words x);
Words fp128_div(Words x, Words y);
Words fp128_exp10(Words x);
Words fp128_exp2(Words x);
Words fp128_exp(Words x);
Words fp128_expm1(Words x);
Words fp128_fabs(Words x);
Words fp128_fdim(Words x, Words y);
Words fp128_floor(Words x);
Words fp128_fma(Words x, Words y, Words z);
Words fp128_fmax(Words x, Words y);
Words fp128_fmin(Words x, Words y);
Words fp128_fmod(Words x, Words y);
Words fp128_frexp(Words x, int* nptr);
Words fp128_hypot(Words x, Words y);
int fp128_ilogb(Words x);
int fp128_isnan(Words x);
int fp128_isunordered(Words x, Words y);
Words fp128_ldexp(Words x, int exp);
Words fp128_log10(Words x);
Words fp128_log1p(Words x);
Words fp128_log2(Words x);
Words fp128_log(Words x);
Words fp128_modf(Words x, Words* iptr);
Words fp128_mul(Words x, Words y);
Words fp128_pow(Words x, Words y);
Words fp128_remainder(Words x, Words y);
Words fp128_rint(Words x);
Words fp128_round(Words x);
Words fp128_sin(Words x);
Words fp128_sinh(Words x);
Words fp128_sqrt(Words x);
Words fp128_sub(Words x, Words y);
Words fp128_tan(Words x);
Words fp128_tanh(Words x);
Words fp128_trunc(Words x);
}  // namespace fp128
}  // namespace emu

#endif
