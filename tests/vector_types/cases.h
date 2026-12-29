// SPDX-License-Identifier: Apache-2.0
// Every vector type and make_ function, with the type, the number and the alignment of its members as CUDA 13.5 has them. The same text is compiled against the emulator and, in device.cu, by nvcc for the GPU.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <type_traits>

// name, type of a member, members, alignment
#define VECTORS \
  X(char1, signed char, 1, 1) \
  X(char2, signed char, 2, 2) \
  X(char3, signed char, 3, 1) \
  X(char4, signed char, 4, 4) \
  X(uchar1, unsigned char, 1, 1) \
  X(uchar2, unsigned char, 2, 2) \
  X(uchar3, unsigned char, 3, 1) \
  X(uchar4, unsigned char, 4, 4) \
  X(short1, short, 1, 2) \
  X(short2, short, 2, 4) \
  X(short3, short, 3, 2) \
  X(short4, short, 4, 8) \
  X(ushort1, unsigned short, 1, 2) \
  X(ushort2, unsigned short, 2, 4) \
  X(ushort3, unsigned short, 3, 2) \
  X(ushort4, unsigned short, 4, 8) \
  X(int1, int, 1, 4) \
  X(int2, int, 2, 8) \
  X(int3, int, 3, 4) \
  X(int4, int, 4, 16) \
  X(uint1, unsigned int, 1, 4) \
  X(uint2, unsigned int, 2, 8) \
  X(uint3, unsigned int, 3, 4) \
  X(uint4, unsigned int, 4, 16) \
  X(long1, long, 1, 8) \
  X(long2, long, 2, 16) \
  X(long3, long, 3, 8) \
  X(long4, long, 4, 16) \
  X(long4_16a, long, 4, 16) \
  X(long4_32a, long, 4, 32) \
  X(ulong1, unsigned long, 1, 8) \
  X(ulong2, unsigned long, 2, 16) \
  X(ulong3, unsigned long, 3, 8) \
  X(ulong4, unsigned long, 4, 16) \
  X(ulong4_16a, unsigned long, 4, 16) \
  X(ulong4_32a, unsigned long, 4, 32) \
  X(longlong1, long long, 1, 8) \
  X(longlong2, long long, 2, 16) \
  X(longlong3, long long, 3, 8) \
  X(longlong4, long long, 4, 16) \
  X(longlong4_16a, long long, 4, 16) \
  X(longlong4_32a, long long, 4, 32) \
  X(ulonglong1, unsigned long long, 1, 8) \
  X(ulonglong2, unsigned long long, 2, 16) \
  X(ulonglong3, unsigned long long, 3, 8) \
  X(ulonglong4, unsigned long long, 4, 16) \
  X(ulonglong4_16a, unsigned long long, 4, 16) \
  X(ulonglong4_32a, unsigned long long, 4, 32) \
  X(float1, float, 1, 4) \
  X(float2, float, 2, 8) \
  X(float3, float, 3, 4) \
  X(float4, float, 4, 16) \
  X(double1, double, 1, 8) \
  X(double2, double, 2, 16) \
  X(double3, double, 3, 8) \
  X(double4, double, 4, 16) \
  X(double4_16a, double, 4, 16) \
  X(double4_32a, double, 4, 32)

struct Input { uint64_t w[4]; };
struct Answer { uint64_t w[4]; };
struct Facts { uint32_t size, align, at[4], inside, whole; };  // inside: where it lies behind one char in a struct, whole: the size of that struct with a char at the end

inline uint64_t mixed(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
// Zeros of both signs, the ends of the integers and of FP32 and FP64, infinities, quiet and signaling NaNs with a payload; then random words.
inline Input input(uint32_t i) {
  static const uint64_t edge[] = {0, ~0ull, 0x8000000000000000ull, 0x7FFFFFFFFFFFFFFFull, 0x8000000080000000ull, 0x7FFFFFFF7FFFFFFFull, 0x8000800080008000ull, 0x7FFF7FFF7FFF7FFFull,
                                  0x8080808080808080ull, 0x7F7F7F7F7F7F7F7Full, 1, 0x000FFFFFFFFFFFFFull, 0x7FF0000000000000ull, 0xFFF0000000000001ull, 0x7FF8000000012345ull, 0xFFFFFFFF00000001ull,
                                  0x7F800000FF800000ull, 0x7F800001FF812345ull, 0x7FC12345FFC00000ull, 0x00000001807FFFFFull};
  constexpr uint32_t n = sizeof edge / sizeof *edge;
  Input r;
  for (uint32_t k = 0; k < 4; ++k) r.w[k] = i < 16 * n ? edge[(i + k * (1 + i / n)) % n] : mixed(4ull * i + k);
  return r;
}

template <class F> struct Members;
template <class R, class... A> struct Members<R (*)(A...)> { static constexpr int count = sizeof...(A); };
#define CALL_1(f) f(v[0])
#define CALL_2(f) f(v[0], v[1])
#define CALL_3(f) f(v[0], v[1], v[2])
#define CALL_4(f) f(v[0], v[1], v[2], v[3])
#define PLACE_1(T) offsetof(T, x), 0, 0, 0
#define PLACE_2(T) offsetof(T, x), offsetof(T, y), 0, 0
#define PLACE_3(T) offsetof(T, x), offsetof(T, y), offsetof(T, z), 0
#define PLACE_4(T) offsetof(T, x), offsetof(T, y), offsetof(T, z), offsetof(T, w)
#define TYPES_1(B) B
#define TYPES_2(B) B, B
#define TYPES_3(B) B, B, B
#define TYPES_4(B) B, B, B, B
#define LAST_1 x
#define LAST_2 y
#define LAST_3 z
#define LAST_4 w
#define X(T, B, N, ALIGN)                                                                                                      \
  static_assert(std::is_same<decltype(&make_##T), T (*)(TYPES_##N(B))>::value, "make_" #T);                                     \
  static_assert(std::is_same<decltype(T::x), B>::value && std::is_same<decltype(T::LAST_##N), B>::value, #T);                    \
  static_assert(std::is_trivial<T>::value && std::is_standard_layout<T>::value && std::is_aggregate<T>::value, #T);            \
  static_assert(alignof(T) == ALIGN && sizeof(T) == N * sizeof(B), #T);                                                         \
  struct Case_##T {                                                                                                             \
    static __host__ __device__ void facts(Facts* f) {                                                                           \
      struct Inside { char before; T value; char behind; };                                                                     \
      *f = Facts{sizeof(T), alignof(T), {PLACE_##N(T)}, offsetof(Inside, value), sizeof(Inside)};                               \
    }                                                                                                                           \
    static __host__ __device__ void answer(const Input& in, Answer* out) {                                                      \
      B v[4];                                                                                                                   \
      memcpy(v, &in, sizeof v);                                                                                                 \
      const T t = CALL_##N(make_##T);                                                                                           \
      *out = Answer{};                                                                                                          \
      memcpy(out, &t, sizeof t);                                                                                                \
    }                                                                                                                           \
  };
VECTORS
#undef X

// dim3 has constructors. It goes from three numbers through uint3 and back, and takes 1 for what is not given.
static_assert(std::is_standard_layout<dim3>::value && sizeof(dim3) == 12 && alignof(dim3) == 4, "dim3");
static_assert(std::is_convertible<uint3, dim3>::value && std::is_convertible<dim3, uint3>::value && std::is_convertible<unsigned, dim3>::value, "dim3");
static_assert(dim3().x == 1 && dim3(7).x == 7 && dim3(7).y == 1 && dim3(7, 8).z == 1 && uint3(dim3(uint3{4, 5, 6})).z == 6, "dim3");
struct Case_dim3 {
  static __host__ __device__ void facts(Facts* f) {
    struct Inside { char before; dim3 value; char behind; };
    *f = Facts{sizeof(dim3), alignof(dim3), {PLACE_3(dim3)}, offsetof(Inside, value), sizeof(Inside)};
  }
  static __host__ __device__ void answer(const Input& in, Answer* out) {
    unsigned v[4];
    memcpy(v, &in, sizeof v);
    const uint3 there = dim3(v[0], v[1], v[2]);
    const dim3 back = there, one = v[3], none;
    const unsigned r[8] = {back.x, back.y, back.z, one.x, one.y, one.z, none.x, none.z};
    memcpy(out, r, sizeof r);
  }
};
