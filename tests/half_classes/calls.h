// SPDX-License-Identifier: Apache-2.0
// Every constructor, conversion and assignment of the classes of cuda_fp16.h and, with TEST_BF16 defined, cuda_bf16.h. The same text is compiled against the emulator and, in device.cu, by nvcc for the GPU.
// w is 16 bits, s FP32, d FP64 and p an integer of 64 bits, all from tests/half/calls.h. An answer is its bytes in one 64-bit number.
#pragma once
#include <string.h>

#include "../half/calls.h"

#ifdef TEST_BF16
typedef __nv_bfloat16 One;
typedef __nv_bfloat162 Two;
typedef __nv_bfloat16_raw Raw;
typedef __nv_bfloat162_raw Raw2;
typedef __half Other;
typedef __half_raw OtherRaw;
#else
typedef __half One;
typedef __half2 Two;
typedef __half_raw Raw;
typedef __half2_raw Raw2;
typedef __nv_bfloat16 Other;
typedef __nv_bfloat16_raw OtherRaw;
#endif
static_assert(sizeof(One) == 2 && alignof(One) == 2 && sizeof(Two) == 4 && alignof(Two) == 4 && sizeof(Raw) == 2 && alignof(Raw) == 2 && sizeof(Raw2) == 4 && alignof(Raw2) == 4, "sizes");

template <class R> __host__ __device__ inline R raw(uint16_t w) {
  R r;
  r.x = w;
  return r;
}
template <class T, class V> __host__ __device__ inline T made(V v) { return T(v); }
template <class T, class V> __host__ __device__ inline T turned(V v) { return v; }  // without a name of the type, as an argument is
template <class T, class V> __host__ __device__ inline T given(V v) {
  T t = raw<Raw>(0x5555);
  T& r = (t = v);
  return &r == &t ? t : T(raw<Raw>(0xDEAD));
}
template <class T> __host__ __device__ inline T given_volatile(uint16_t w) {
  volatile T t = raw<Raw>(0x5555);
  const Raw r = raw<Raw>(w);
  volatile T& there = (t = r);
  return T(static_cast<Raw>(there));
}
template <class T> __host__ __device__ inline T volatile_given(uint16_t w) {
  volatile T t = raw<Raw>(0x5555);
  volatile Raw r;
  r.x = w;
  volatile T& there = (t = r);
  return T(static_cast<Raw>(there));
}
__host__ __device__ inline Raw2 raw2(uint16_t x, uint16_t y) {
  Raw2 r;
  r.x = x, r.y = y;
  return r;
}
__host__ __device__ inline Two pair_given(uint16_t x, uint16_t y, bool from_raw) {
  Two t(raw<Raw>(0x5555), raw<Raw>(0x5555)), u(raw2(x, y));
  if (from_raw) t = raw2(x, y);
  else t = u;
  return t;
}
__host__ __device__ inline Two pair_moved(uint16_t x, uint16_t y) {
  Two t(raw<Raw>(0x5555), raw<Raw>(0x5555));
  t = Two(raw2(x, y));
  return Two(static_cast<Two&&>(t));
}

// A loop with numbers of C++ in it, as a kernel has it. The GPU has these bits with -fmad=false: else nvcc makes one rounding of the product and the sum, which the emulator never does.
__host__ __device__ inline One steps(One a, int n) {
  One sum = 0;
  for (int i = 0; i < n; ++i) sum += a * One(i) + One(0.5f * float(a));
  return sum;
}

#define FROM_EACH(f) \
  C(f##_float, f<One>(s)) C(f##_double, f<One>(d)) C(f##_short, f<One>(short(p))) C(f##_ushort, f<One>((unsigned short)(p))) C(f##_int, f<One>(int(p))) \
  C(f##_uint, f<One>((unsigned)(p))) C(f##_ll, f<One>((long long)(p))) C(f##_ull, f<One>((unsigned long long)(p))) C(f##_raw, f<One>(raw<Raw>(w)))
#define CASES \
  FROM_EACH(made) FROM_EACH(turned) FROM_EACH(given) \
  C(made_long, made<One>(long(p))) C(made_ulong, made<One>((unsigned long)(p))) C(made_other, made<One>(Other(raw<OtherRaw>(w)))) \
  C(to_float, turned<float>(a)) C(to_schar, turned<signed char>(a)) C(to_uchar, turned<unsigned char>(a)) C(to_char, turned<char>(a)) C(to_short, turned<short>(a)) \
  C(to_ushort, turned<unsigned short>(a)) C(to_int, turned<int>(a)) C(to_uint, turned<unsigned int>(a)) C(to_long, turned<long>(a)) C(to_ulong, turned<unsigned long>(a)) \
  C(to_ll, turned<long long>(a)) C(to_ull, turned<unsigned long long>(a)) C(to_bool, turned<bool>(a)) C(to_raw, turned<Raw>(a)) \
  C(given_volatile, given_volatile<One>(w)) C(volatile_given, volatile_given<One>(w)) \
  C(pair_of_two, Two(a, b)) C(pair_of_raw, Two(raw2(w, v))) C(pair_to_raw, Raw2(Two(a, b))) C(pair_copied, pair_given(w, v, false)) C(pair_given_raw, pair_given(w, v, true)) C(pair_moved, pair_moved(w, v)) \
  C(steps, steps(a, v % 8))

#define C(f, e) k_##f,
enum Case { CASES kCases };
#undef C

template <class T> __host__ __device__ inline uint64_t bytes(const T& v) {
  uint64_t r = 0;
  memcpy(&r, (const void*)&v, sizeof v);
  return r;
}
__host__ __device__ inline uint64_t answer(int f, const Input& in) {
  const uint16_t w = in.h[0], v = in.h[2];
  const One a = raw<Raw>(w), b = raw<Raw>(v);
  float s;
  double d;
  memcpy(&s, in.s, sizeof s);
  memcpy(&d, &in.d, sizeof d);
  const uint64_t p = in.p;
  switch (f) {
#define C(f, e) case k_##f: return bytes(e);
    CASES
#undef C
  }
  return ~0ull;
}
