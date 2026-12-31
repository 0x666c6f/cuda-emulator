// SPDX-License-Identifier: Apache-2.0
// The 38 forms: CUDA's overloads of min and max, and the six functions with names of their own. The same calls and operands are for nvcc (capture.cu) and for the emulator (check.cpp).
#pragma once
#include <stdint.h>
#include <string.h>
#ifdef __CUDACC__
#define BOTH __host__ __device__
#else
#define BOTH
#endif
typedef unsigned int uint;
typedef unsigned long ulong;
typedef long long llong;
typedef unsigned long long ullong;

// name of the form, result, first and second operand, function
#define ONE_NAME(X, f)                                                                                                                         \
  X(f##_int, int, int, int, f) X(f##_uint, uint, uint, uint, f) X(f##_int_uint, uint, int, uint, f) X(f##_uint_int, uint, uint, int, f)          \
  X(f##_long, long, long, long, f) X(f##_ulong, ulong, ulong, ulong, f) X(f##_long_ulong, ulong, long, ulong, f)                                 \
  X(f##_ulong_long, ulong, ulong, long, f) X(f##_llong, llong, llong, llong, f) X(f##_ullong, ullong, ullong, ullong, f)                         \
  X(f##_llong_ullong, ullong, llong, ullong, f) X(f##_ullong_llong, ullong, ullong, llong, f) X(f##_float, float, float, float, f)               \
  X(f##_double, double, double, double, f) X(f##_float_double, double, float, double, f) X(f##_double_float, double, double, float, f)
#define FORMS(X)                                                                                                                               \
  ONE_NAME(X, min) ONE_NAME(X, max) X(umin, uint, uint, uint, umin) X(umax, uint, uint, uint, umax) X(llmin, llong, llong, llong, llmin)         \
  X(llmax, llong, llong, llong, llmax) X(ullmin, ullong, ullong, ullong, ullmin) X(ullmax, ullong, ullong, ullong, ullmax)

// 64 operands of each type: limits and special values, then words without a pattern. Each form gets all 4,096 pairs.
constexpr int kOperands = 64;
template <class T, class W> BOTH T from_word(W w) { T v; memcpy(&v, &w, sizeof v); return v; }
BOTH inline uint64_t mixed(uint64_t x) { x += 0x9E3779B97F4A7C15u; x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9u; x = (x ^ x >> 27) * 0x94D049BB133111EBu; return x ^ x >> 31; }
template <class T> struct Operand {  // whole numbers
  BOTH static T at(int i) {
    const uint64_t top = uint64_t(1) << (8 * sizeof(T) - 1);
    const uint64_t w[] = {0, 1, 2, ~uint64_t(0), ~uint64_t(1), top, top + 1, top - 1, top - 2, 0x7FFFFFFFu, 0x80000000u, 0x80000001u, 0xFFFFFFFFu, uint64_t(1) << 32, (uint64_t(1) << 32) + 1, 1000};
    return T(i < 16 ? w[i] : mixed(uint64_t(i)));
  }
};
template <> struct Operand<float> {
  BOTH static float at(int i) {
    const uint32_t w[] = {0, 1, 0x00400000u, 0x007FFFFFu, 0x00800000u, 0x3F800000u, 0x3F800001u, 0x40200000u, 0x7F7FFFFFu, 0x7F800000u, 0x7F800001u, 0x7FC00000u, 0x7FC12345u, 0x7FFFFFFFu};
    return from_word<float>(i < 28 ? w[i / 2] | uint32_t(i & 1) << 31 : uint32_t(mixed(uint64_t(i))));
  }
};
template <> struct Operand<double> {
  BOTH static double at(int i) {
    const uint64_t w[] = {0, 1, 0x0008000000000000u, 0x000FFFFFFFFFFFFFu, 0x0010000000000000u, 0x3FF0000000000000u, 0x3FF0000000000001u, 0x3FF0000020000000u, 0x4004000000000000u, 0x36A0000000000000u, 0x380FFFFFC0000000u,
                          0x47EFFFFFE0000000u, 0x7FEFFFFFFFFFFFFFu, 0x7FF0000000000000u, 0x7FF0000000000001u, 0x7FF8000000000000u, 0x7FF8000012345678u, 0x7FFFFFFFFFFFFFFFu};
    return from_word<double>(i < 36 ? w[i / 2] | uint64_t(i & 1) << 63 : mixed(uint64_t(i)));
  }
};
BOTH inline uint64_t word_of(float v) { uint32_t w; memcpy(&w, &v, 4); return w; }
BOTH inline uint64_t word_of(double v) { uint64_t w; memcpy(&w, &v, 8); return w; }
template <class T> BOTH uint64_t word_of(T v) { return uint64_t(v); }
