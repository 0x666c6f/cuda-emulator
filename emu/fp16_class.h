// SPDX-License-Identifier: Apache-2.0
// FP16 and BF16 as CUDA's classes, with CUDA_EMU_ENABLE_HALF_CLASSES: numbers that are made from and turn into every number type of C++.
// The first macro makes the classes, before the functions of half.h or include/cuda_bf16.h. The second has their members, behind those functions, and each is the function that CUDA has there.
#ifndef CUDA_EMU_FP16_CLASS_H
#define CUDA_EMU_FP16_CLASS_H

#include "fp16_raw.h"

#ifdef CUDA_EMU_ENABLE_HALF_CLASSES
struct __half;
struct __nv_bfloat16;
#endif

// OTHER is the other of the two types. As with CUDA, only that one has to be asked for by name. MOVED is T2&& as that type's header has it.
#define CUDA_EMU_FP16_CLASSES(T, T2, OTHER, MOVED)                          \
  struct alignas(2) T {                                                     \
    union {                                                                 \
      uint16_t __x;                                                         \
      uint16_t code;                                                        \
    };                                                                      \
    T() = default;                                                          \
    constexpr T(const T##_raw& r) : __x(r.x) {}                             \
    T& operator=(const T##_raw& r);                                         \
    volatile T& operator=(const T##_raw& r) volatile;                       \
    volatile T& operator=(const volatile T##_raw& r) volatile;              \
    operator T##_raw() const;                                               \
    operator T##_raw() const volatile;                                      \
    explicit T(OTHER v);                                                    \
    T(float v);                                                             \
    T(double v);                                                            \
    T(short v);                                                             \
    T(unsigned short v);                                                    \
    T(int v);                                                               \
    T(unsigned int v);                                                      \
    T(long v);                                                              \
    T(unsigned long v);                                                     \
    T(long long v);                                                         \
    T(unsigned long long v);                                                \
    T& operator=(float v);                                                  \
    T& operator=(double v);                                                 \
    T& operator=(short v);                                                  \
    T& operator=(unsigned short v);                                         \
    T& operator=(int v);                                                    \
    T& operator=(unsigned int v);                                           \
    T& operator=(long long v);                                              \
    T& operator=(unsigned long long v);                                     \
    operator float() const;                                                 \
    operator signed char() const;                                           \
    operator unsigned char() const;                                         \
    operator char() const;                                                  \
    operator short() const;                                                 \
    operator unsigned short() const;                                        \
    operator int() const;                                                   \
    operator unsigned int() const;                                          \
    operator long() const;                                                  \
    operator unsigned long() const;                                         \
    operator long long() const;                                             \
    operator unsigned long long() const;                                    \
    operator bool() const;                                                  \
  };                                                                        \
  struct alignas(4) T2 {                                                    \
    T x, y; /* x is the low half of a register */                           \
    using cuda_emu_pair = T2; /* for emu::pair_class */                     \
    T2() = default;                                                         \
    T2(const T2& v) : x(v.x), y(v.y) {}                                     \
    T2(MOVED v) : x(v.x), y(v.y) {}                                         \
    constexpr T2(const T& a, const T& b) : x(a), y(b) {}                    \
    T2(const T2##_raw& r) : x(T##_raw{r.x}), y(T##_raw{r.y}) {}             \
    T2& operator=(const T2& v) { return x = v.x, y = v.y, *this; }          \
    T2& operator=(MOVED v) { return x = v.x, y = v.y, *this; }              \
    T2& operator=(const T2##_raw& r) { return x.code = r.x, y.code = r.y, *this; } \
    operator T2##_raw() const { return {x.code, y.code}; }                  \
  };

// name is what CUDA's functions call the type: half or bfloat16
#define CUDA_EMU_FP16_FROM(T, name, V, f)            \
  inline T::T(V v) : code(f(v).code) {}              \
  inline T& T::operator=(V v) { return code = f(v).code, *this; }
#define CUDA_EMU_FP16_MEMBERS(T, name)                                                                         \
  inline T& T::operator=(const T##_raw& r) { return code = r.x, *this; }                                        \
  inline volatile T& T::operator=(const T##_raw& r) volatile { return code = r.x, *this; }                      \
  inline volatile T& T::operator=(const volatile T##_raw& r) volatile { return code = r.x, *this; }             \
  inline T::operator T##_raw() const { return {code}; }                                                         \
  inline T::operator T##_raw() const volatile { return {code}; }                                                \
  CUDA_EMU_FP16_FROM(T, name, float, __float2##name)                                                            \
  CUDA_EMU_FP16_FROM(T, name, double, __double2##name)                                                          \
  CUDA_EMU_FP16_FROM(T, name, short, __short2##name##_rn)                                                       \
  CUDA_EMU_FP16_FROM(T, name, unsigned short, __ushort2##name##_rn)                                             \
  CUDA_EMU_FP16_FROM(T, name, int, __int2##name##_rn)                                                           \
  CUDA_EMU_FP16_FROM(T, name, unsigned int, __uint2##name##_rn)                                                 \
  CUDA_EMU_FP16_FROM(T, name, long long, __ll2##name##_rn)                                                      \
  CUDA_EMU_FP16_FROM(T, name, unsigned long long, __ull2##name##_rn)                                            \
  inline T::T(long v) : code(__ll2##name##_rn(v).code) {}                                                       \
  inline T::T(unsigned long v) : code(__ull2##name##_rn(v).code) {}                                             \
  inline T::operator float() const { return __##name##2float(*this); }                                          \
  inline T::operator signed char() const { return __##name##2char_rz(*this); }                                  \
  inline T::operator unsigned char() const { return __##name##2uchar_rz(*this); }                               \
  inline T::operator char() const { return char(-1) < char(0) ? char(__##name##2char_rz(*this)) : char(__##name##2uchar_rz(*this)); } \
  inline T::operator short() const { return __##name##2short_rz(*this); }                                       \
  inline T::operator unsigned short() const { return __##name##2ushort_rz(*this); }                             \
  inline T::operator int() const { return __##name##2int_rz(*this); }                                           \
  inline T::operator unsigned int() const { return __##name##2uint_rz(*this); }                                 \
  inline T::operator long() const { return __##name##2ll_rz(*this); }                                           \
  inline T::operator unsigned long() const { return __##name##2ull_rz(*this); }                                 \
  inline T::operator long long() const { return __##name##2ll_rz(*this); }                                      \
  inline T::operator unsigned long long() const { return __##name##2ull_rz(*this); }                            \
  inline T::operator bool() const { return code & 0x7FFF; }

#endif
