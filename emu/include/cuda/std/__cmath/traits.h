// SPDX-License-Identifier: Apache-2.0
// In front of <cuda/std/__cmath/traits.h> in libcu++. For g++ its isgreater, isgreaterequal, isless, islessequal and islessgreater take the compiler's builtins, or in CUDA 13.0 the C++ library's
// functions, which see a subnormal float where a GPU with -ftz=true has 0. With CUDA_EMU_FTZ they compare 0 here too. isunordered asks for NaNs alone, so its answers stay.
#ifndef CUDA_EMU_CMATH_TRAITS_H
#define CUDA_EMU_CMATH_TRAITS_H

#if !__has_include_next(<cuda/std/__cmath/traits.h>)
#error "libcu++ is not on the include path: add the toolkit's include/cccl behind the emulator's include"
#endif

#ifdef CUDA_EMU_FTZ
#include <math.h>  // first, with <cmath> in it, so that their own uses of the builtins stay as they are
#include_next <cuda/std/__type_traits/promote.h>
constexpr float cuda_emu_ftz_operand(float x) { return x > -0x1p-126f && x < 0x1p-126f ? 0.0f : x; }
template <class T> constexpr T cuda_emu_ftz_operand(T x) { return x; }
#define CUDA_EMU_FTZ_COMPARE(name) \
  template <class T> constexpr bool cuda_emu_ftz_##name(T x, T y) { return __builtin_##name(cuda_emu_ftz_operand(x), cuda_emu_ftz_operand(y)); }
CUDA_EMU_FTZ_COMPARE(isgreater)
CUDA_EMU_FTZ_COMPARE(isgreaterequal)
CUDA_EMU_FTZ_COMPARE(isless)
CUDA_EMU_FTZ_COMPARE(islessequal)
CUDA_EMU_FTZ_COMPARE(islessgreater)
#undef CUDA_EMU_FTZ_COMPARE
#if CCCL_VERSION < 3001000
// It casts both operands to __promote_t of their types and calls ::isgreater: a type of its own in the place of float picks these.
struct cuda_emu_ftz_float {
  float value;
  template <class T> constexpr explicit cuda_emu_ftz_float(T x) : value(static_cast<float>(x)) {}
  constexpr operator float() const { return value; }  // for isunordered, which takes isnan of both
};
template <class T> struct cuda_emu_ftz_type { typedef T type; };
template <> struct cuda_emu_ftz_type<float> { typedef cuda_emu_ftz_float type; };
template <class T, class U> using cuda_emu_ftz_promote_t = typename cuda_emu_ftz_type<cuda::std::__promote_t<T, U>>::type;
constexpr bool isgreater(cuda_emu_ftz_float x, cuda_emu_ftz_float y) { return cuda_emu_ftz_isgreater(x.value, y.value); }
constexpr bool isgreaterequal(cuda_emu_ftz_float x, cuda_emu_ftz_float y) { return cuda_emu_ftz_isgreaterequal(x.value, y.value); }
constexpr bool isless(cuda_emu_ftz_float x, cuda_emu_ftz_float y) { return cuda_emu_ftz_isless(x.value, y.value); }
constexpr bool islessequal(cuda_emu_ftz_float x, cuda_emu_ftz_float y) { return cuda_emu_ftz_islessequal(x.value, y.value); }
constexpr bool islessgreater(cuda_emu_ftz_float x, cuda_emu_ftz_float y) { return cuda_emu_ftz_islessgreater(x.value, y.value); }
#define __promote_t cuda_emu_ftz_promote_t
#endif
#define __builtin_isgreater cuda_emu_ftz_isgreater
#define __builtin_isgreaterequal cuda_emu_ftz_isgreaterequal
#define __builtin_isless cuda_emu_ftz_isless
#define __builtin_islessequal cuda_emu_ftz_islessequal
#define __builtin_islessgreater cuda_emu_ftz_islessgreater
#endif

#include_next <cuda/std/__cmath/traits.h>

#if defined(CUDA_EMU_FTZ) && !defined(__promote_t) && !defined(_CCCL_BUILTIN_ISGREATER)
#error "this libcu++ writes its float comparisons in a way that the emulator does not know, so with CUDA_EMU_FTZ they would keep subnormal numbers"
#endif

#undef __promote_t
#undef __builtin_isgreater
#undef __builtin_isgreaterequal
#undef __builtin_isless
#undef __builtin_islessequal
#undef __builtin_islessgreater

#endif
