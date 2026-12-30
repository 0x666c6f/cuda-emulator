// SPDX-License-Identifier: Apache-2.0
// In front of libstdc++'s header of this name, which <cmath> and <cstdlib> include. It takes all of it, but declares std::abs(float) as a template. The calls, their
// types and values stay the same, and a function that is no template is the better match: device_math.h adds that one, with a GB10's results. No macro has the name
// abs, so a class can have a member of that name. Without device_math.h a file has the library's function. Outside API 1.
#pragma GCC system_header
#ifndef CUDA_EMULATOR_STD_ABS_H
#define CUDA_EMULATOR_STD_ABS_H
#include <bits/c++config.h>
// The C library's headers first, as the library's own header has them: they need the type float.
#define _GLIBCXX_INCLUDE_NEXT_C_HEADERS
#include_next <stdlib.h>
#ifdef __CORRECT_ISO_CPP_MATH_H_PROTO
#include_next <math.h>
#endif
#undef _GLIBCXX_INCLUDE_NEXT_C_HEADERS

namespace emu {
namespace library_abs {
struct Float { float value; };  // what the library's abs(float) takes instead, so that nobody calls it
constexpr Float magnitude(Float x) { return x; }
template <class T> constexpr T magnitude(T x) { return T(__builtin_fabsf(float(x))); }  // of the narrow types of C++23
}  // namespace library_abs
}  // namespace emu
#pragma push_macro("float")
#pragma push_macro("__builtin_fabsf")
#undef float
#undef __builtin_fabsf
#define float ::emu::library_abs::Float
#define __builtin_fabsf(x) ::emu::library_abs::magnitude(x)
#include_next <bits/std_abs.h>
#pragma pop_macro("__builtin_fabsf")
#pragma pop_macro("float")
namespace std {
template <int = 0> inline constexpr float abs(float x) { return __builtin_fabsf(x); }
}  // namespace std
#endif
