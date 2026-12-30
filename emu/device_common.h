// SPDX-License-Identifier: Apache-2.0
// Small functions that nvcc declares in every file. nvcc.h includes this.
#ifndef CUDA_EMULATOR_DEVICE_COMMON_H
#define CUDA_EMULATOR_DEVICE_COMMON_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "rounding.h"

static inline unsigned int umin(unsigned int a, unsigned int b) { return a < b ? a : b; }
static inline unsigned int umax(unsigned int a, unsigned int b) { return a < b ? b : a; }
static inline long long int llmin(long long int a, long long int b) { return a < b ? a : b; }
static inline long long int llmax(long long int a, long long int b) { return a < b ? b : a; }
static inline unsigned long long int ullmin(unsigned long long int a, unsigned long long int b) { return a < b ? a : b; }
static inline unsigned long long int ullmax(unsigned long long int a, unsigned long long int b) { return a < b ? b : a; }

// min and max as CUDA has them. An int beside an unsigned int becomes unsigned. A zero with a sign is less than one without, and a number is taken before
// a NaN. Two NaNs give 0x7FFFFFFF in FP32, and one of the two in FP64. With CUDA_EMU_FTZ a subnormal float is a zero, also beside a double, and a NaN float beside a double is 0x7FFFFFFF.
#define CUDA_EMU_ORDERED(R, A, B)                                                          \
  static inline R min(const A a, const B b) { return (R)a < (R)b ? (R)a : (R)b; }          \
  static inline R max(const A a, const B b) { return (R)a < (R)b ? (R)b : (R)a; }
CUDA_EMU_ORDERED(int, int, int)
CUDA_EMU_ORDERED(long int, long int, long int)
CUDA_EMU_ORDERED(long long int, long long int, long long int)
#define CUDA_EMU_ORDERED_WITHOUT_SIGN(S) \
  CUDA_EMU_ORDERED(unsigned S, unsigned S, unsigned S) CUDA_EMU_ORDERED(unsigned S, S, unsigned S) CUDA_EMU_ORDERED(unsigned S, unsigned S, S)
CUDA_EMU_ORDERED_WITHOUT_SIGN(int)
CUDA_EMU_ORDERED_WITHOUT_SIGN(long int)
CUDA_EMU_ORDERED_WITHOUT_SIGN(long long int)
#undef CUDA_EMU_ORDERED_WITHOUT_SIGN
#undef CUDA_EMU_ORDERED
namespace emu {
template <class F> inline typename F::Value extreme(typename F::Value a, typename F::Value b, bool larger) {
  if (a != a || b != b) return a == a ? a : b == b ? b : rounding::add<F, rounding::rn>(a, b);
  return a == b ? ((__builtin_signbit(a) != 0) != larger ? a : b) : (a < b) != larger ? a : b;
}
}  // namespace emu
namespace emu {
inline float operand(float v) {
#ifdef CUDA_EMU_FTZ
  if (__builtin_fabsf(v) < __FLT_MIN__) return __builtin_copysignf(0, v);
#endif
  return v;
}
inline double operand(double v) { return v; }
// Beside a double
inline double wide(double v) { return v; }
inline double wide(float v) {
#ifdef CUDA_EMU_FTZ
  if (v != v) return __builtin_nanf("0x3fffff");
#endif
  return operand(v);
}
}  // namespace emu
static inline float min(const float a, const float b) { return emu::extreme<emu::rounding::F32>(emu::operand(a), emu::operand(b), false); }
static inline float max(const float a, const float b) { return emu::extreme<emu::rounding::F32>(emu::operand(a), emu::operand(b), true); }
// Two NaNs in FP64 give the second one, and a float beside a double is the second for nvcc
#define CUDA_EMU_ORDERED(A, B, first, second)                                                                                          \
  static inline double min(const A a, const B b) { return emu::extreme<emu::rounding::F64>(emu::wide(first), emu::wide(second), false); }    \
  static inline double max(const A a, const B b) { return emu::extreme<emu::rounding::F64>(emu::wide(first), emu::wide(second), true); }
CUDA_EMU_ORDERED(double, double, a, b)
CUDA_EMU_ORDERED(float, double, b, a)
CUDA_EMU_ORDERED(double, float, a, b)
#undef CUDA_EMU_ORDERED

[[maybe_unused]] static const int warpSize = 32;

// Memory for free(). An alignment that is no power of two gives a null pointer.
static inline void* __nv_aligned_device_malloc(size_t size, size_t align) {
  void* p = nullptr;
  return align && !(align & (align - 1)) && !posix_memalign(&p, align < sizeof(void*) ? sizeof(void*) : align, size) ? p : nullptr;
}

#endif
