// Arguments of an exact type from the 64-bit words of the input, in source for CUDA alone. in points at the four words of a thread.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp6.h>
#include <cuda_fp8.h>

typedef unsigned long long word_t;
template <class T> struct Of;  // no type without a rule
#define OF(T, e) \
  template <> struct Of<T> { static __device__ __forceinline__ T from(word_t w) { return e; } };
OF(char, char(w)) OF(signed char, (signed char)w) OF(unsigned char, (unsigned char)w)
OF(short, short(w)) OF(unsigned short, (unsigned short)w) OF(int, int(w)) OF(unsigned int, (unsigned int)w)
OF(long, long(w)) OF(unsigned long, (unsigned long)w) OF(long long, (long long)w) OF(unsigned long long, w)
OF(float, __uint_as_float((unsigned int)w)) OF(double, __longlong_as_double((long long)w))
OF(half, __ushort_as_half((unsigned short)w)) OF(half2, __halves2half2(__ushort_as_half((unsigned short)w), __ushort_as_half((unsigned short)(w >> 16))))
OF(__nv_bfloat16, __ushort_as_bfloat16((unsigned short)(w >> 16)))
OF(__nv_bfloat162, __halves2bfloat162(__ushort_as_bfloat16((unsigned short)(w >> 16)), __ushort_as_bfloat16((unsigned short)(w >> 48))))
OF(float2, make_float2(__uint_as_float((unsigned int)w), __uint_as_float((unsigned int)(w >> 32))))
#undef OF
template <> struct Of<double2> { static __device__ __forceinline__ double2 from(word_t w) { double2 d; d.x = __longlong_as_double((long long)w); d.y = __longlong_as_double((long long)(w << 32 | w >> 32)); return d; } };
#define RAW(T, U, s) \
  template <> struct Of<T> { static __device__ __forceinline__ T from(word_t w) { T r; r.x = (U)(w >> s); return r; } };
#define RAW2(T, U, s) \
  template <> struct Of<T> { static __device__ __forceinline__ T from(word_t w) { T r; r.x = (U)(w >> s); r.y = (U)(w >> (s ^ 32)); return r; } };
RAW(__half_raw, unsigned short, 0) RAW2(__half2_raw, unsigned short, 0) RAW(__nv_bfloat16_raw, unsigned short, 16) RAW2(__nv_bfloat162_raw, unsigned short, 16)
#undef RAW
#undef RAW2
#define CHOICE(T, n) \
  template <> struct Of<T> { static __device__ __forceinline__ T from(word_t w) { return T((w ^ w >> 7) % n); } };
CHOICE(cudaRoundMode, 4) CHOICE(__nv_saturation_t, 2) CHOICE(__nv_fp8_interpretation_t, 2) CHOICE(__nv_fp6_interpretation_t, 2)
#undef CHOICE
template <> struct Of<__nv_fp4_interpretation_t> { static __device__ __forceinline__ __nv_fp4_interpretation_t from(word_t) { return __NV_E2M1; } };  // the only one

template <class T, int K> __device__ __forceinline__ T arg(const word_t* in) { return Of<T>::from(in[K]); }
// an integer of any number of digits, with its sign
template <class T> __device__ __forceinline__ T wide(const word_t* in) { return T(Of<T>::from(in[0]) >> (in[3] % (8 * sizeof(T)))); }
// one of a few values that all lanes of a warp know
template <class T> __device__ __forceinline__ T few(word_t common, word_t choice) { return Of<T>::from(common ^ choice * 0x0001000100010001ull); }
// the word that is in memory, for half of the threads, and another one for the rest
template <class T> __device__ __forceinline__ T sometimes(const word_t* in, T before) { return in[3] & 1 ? before : Of<T>::from(in[1]); }
// an element of the input itself, at a place of the thread's
template <class T> __device__ __forceinline__ const T* at(const word_t* in) { return reinterpret_cast<const T*>(in) + in[3] % (32 / sizeof(T)); }

// the bits of a result
__device__ __forceinline__ word_t word(word_t v) { return v; }
__device__ __forceinline__ word_t word(long long v) { return v; }
__device__ __forceinline__ word_t word(unsigned long v) { return v; }
__device__ __forceinline__ word_t word(long v) { return v; }
__device__ __forceinline__ word_t word(unsigned int v) { return v; }
__device__ __forceinline__ word_t word(int v) { return (unsigned int)v; }
__device__ __forceinline__ word_t word(bool v) { return v; }
__device__ __forceinline__ word_t word(char v) { return (unsigned char)v; }
__device__ __forceinline__ word_t word(signed char v) { return (unsigned char)v; }
__device__ __forceinline__ word_t word(unsigned char v) { return v; }
__device__ __forceinline__ word_t word(short v) { return (unsigned short)v; }
__device__ __forceinline__ word_t word(unsigned short v) { return v; }
__device__ __forceinline__ word_t word(float v) { return __float_as_uint(v); }
__device__ __forceinline__ word_t word(double v) { return (word_t)__double_as_longlong(v); }
__device__ __forceinline__ word_t word(half v) { return __half_as_ushort(v); }
__device__ __forceinline__ word_t word(half2 v) { return word(__low2half(v)) | word(__high2half(v)) << 16; }
__device__ __forceinline__ word_t word(__nv_bfloat16 v) { return __bfloat16_as_ushort(v); }
__device__ __forceinline__ word_t word(__nv_bfloat162 v) { return word(__low2bfloat16(v)) | word(__high2bfloat16(v)) << 16; }
__device__ __forceinline__ word_t word(__half_raw v) { return v.x; }
__device__ __forceinline__ word_t word(__half2_raw v) { return v.x | (word_t)v.y << 16; }
__device__ __forceinline__ word_t word(__nv_bfloat16_raw v) { return v.x; }
__device__ __forceinline__ word_t word(__nv_bfloat162_raw v) { return v.x | (word_t)v.y << 16; }
__device__ __forceinline__ word_t word(short2 v) { return word(v.x) | word(v.y) << 16; }
__device__ __forceinline__ word_t word(uint2 v) { return v.x | (word_t)v.y << 32; }
__device__ __forceinline__ word_t word(float2 v) { return word(v.x) | word(v.y) << 32; }
__device__ __forceinline__ word_t word(dim3 v) { return v.x | (word_t)v.y << 20 | (word_t)v.z << 40; }
#define PAIR(T, n) \
  __device__ __forceinline__ word_t word(T v) { return word(v.x) | word(v.y) << n; }
#define FOUR(T, n) \
  __device__ __forceinline__ word_t word(T v) { return word(v.x) | word(v.y) << n | word(v.z) << 2 * n | word(v.w) << 3 * n; }
PAIR(char2, 8) PAIR(uchar2, 8) PAIR(ushort2, 16) PAIR(int2, 32) FOUR(char4, 8) FOUR(uchar4, 8) FOUR(short4, 16) FOUR(ushort4, 16)
#undef PAIR
#undef FOUR
// 128 bits in 64: each half times an odd number of its own, so a change of one word shows
__device__ __forceinline__ word_t word(double2 v) { return word(v.x) * 3 + word(v.y) * 0x9e3779b97f4a7c15ull; }
__device__ __forceinline__ word_t word(uint4 v) { return (v.x | (word_t)v.y << 32) * 3 + (v.z | (word_t)v.w << 32) * 0x9e3779b97f4a7c15ull; }
__device__ __forceinline__ word_t word(float4 v) { return (word(v.x) | word(v.y) << 32) * 3 + (word(v.z) | word(v.w) << 32) * 0x9e3779b97f4a7c15ull; }
__device__ __forceinline__ word_t word(int4 v) { return (word(v.x) | word(v.y) << 32) * 3 + (word(v.z) | word(v.w) << 32) * 0x9e3779b97f4a7c15ull; }
__device__ __forceinline__ word_t word(longlong2 v) { return word(v.x) * 3 + word(v.y) * 0x9e3779b97f4a7c15ull; }
__device__ __forceinline__ word_t word(ulonglong2 v) { return v.x * 3 + v.y * 0x9e3779b97f4a7c15ull; }
