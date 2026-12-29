// SPDX-License-Identifier: Apache-2.0
// The atomics on FP16, BF16, float2, float4 and 128 bits, called once on a word of its own. The same text is compiled against the emulator and, in device.cu, by nvcc for the GPU.
#pragma once
#include <stdint.h>
#include <string.h>

struct alignas(16) Words { uint64_t at[2]; };
struct Input { Words word, value, compare; };
struct Answer { Words before, behind; };
struct alignas(16) Pointer { uint64_t tag, address; };  // a type of the user's own, as in a lock-free list

inline uint64_t mixed(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
// Input i has eight pairs of 16-bit numbers for FP16 and BF16, and four pairs of float: edges against each other, then random ones, near ones of the other sign, and small ones.
inline Input input(uint64_t i) {
  const uint16_t e16[] = {0, 1, 2, 0x3FF, 0x400, 0x401, 0x7F, 0x80, 0x81, 0x3C00, 0x3C01, 0x3F80, 0x7BFF, 0x7C00, 0x7C01, 0x7E00, 0x7F7F, 0x7F80, 0x7F81, 0x7FC0, 0x7FFF, 0x5555, 0x1000, 0x3800};
  const uint32_t e32[] = {0, 1, 0x007FFFFF, 0x00800000, 0x00800001, 0x3F800000, 0x7F7FFFFF, 0x7F800000, 0x7F800001, 0x7FC12345, 0x73000000, 0x33800000};
  Input in;
  uint64_t r = i * 32;
  const auto draw = [&] { return mixed(++r); };
  uint32_t a[4], b[4];
  for (uint32_t k = 0; k < 4; ++k) {
    const uint64_t u = draw(), v = draw();
    a[k] = uint32_t(u), b[k] = uint32_t(v);
    const uint32_t kind = i < 2304 ? 0 : uint32_t(i % 8);
    if (kind == 0) {  // edges of 16 bits in elements 0 and 1, and of 32 bits in 2 and 3
      const uint64_t n = i < 2304 ? i + 577 * k : v;
      const auto of = [&](uint64_t m) { return uint32_t(e16[m % 24] | (m / 24 % 2) << 15); };
      a[k] = k < 2 ? of(n) | of(u) << 16 : e32[n % 12] | uint32_t(n / 12 % 2) << 31;
      b[k] = k < 2 ? of(n / 48) | of(v >> 32) << 16 : e32[n / 24 % 12] | uint32_t(n / 288 % 2) << 31;
    }
    if (kind == 1) b[k] = a[k] ^ 0x80008000u ^ (uint32_t(v) & 0x000F000Fu);
    if (kind == 2) a[k] &= 0x83FF83FFu, b[k] &= 0x87FF87FFu;
    if (kind == 3) a[k] &= 0x80FF80FFu, b[k] &= 0x81FF81FFu;
    if (kind == 4) b[k] = (a[k] & 0x7F807F80u) + (b[k] & 0x80FF80FFu);
    if (kind == 5) b[k] = (a[k] & 0x7C007C00u) + (b[k] & 0x83FF83FFu);
  }
  memcpy(&in.word, a, 16);
  memcpy(&in.value, b, 16);
  in.compare = in.word;
  const uint64_t w = draw();
  if (w % 4 == 1) in.compare.at[0] ^= 1ull << (w >> 8) % 64;  // unlike in one bit alone
  if (w % 4 == 2) in.compare.at[1] ^= 1ull << (w >> 8) % 64;
  return in;
}

#define SCOPES(f, T) ONE(f, T) ONE(f##_block, T) ONE(f##_system, T)
#define CALLS                                                                                                              \
  ONE(atomicAdd, __half) ONE(atomicAdd, __half2) ONE(atomicAdd, __nv_bfloat16) ONE(atomicAdd, __nv_bfloat162)              \
  SCOPES(atomicAdd, float2) SCOPES(atomicAdd, float4) SCOPES(atomicExch, Pointer) SCOPES(atomicExch, uint4)                \
  TWO(atomicCAS, Pointer) TWO(atomicCAS_block, Pointer) TWO(atomicCAS_system, Pointer)
#define ONE(f, T) CALL(f, T, f(at, value))
#define TWO(f, T) CALL(f, T, f(at, compare, value))

#ifdef __CUDACC__
#define ON_DEVICE __host__ __device__
#define ON_CALL __device__
#else
#define ON_DEVICE
#define ON_CALL
#endif
// float2 and float4 are the types whose atomics a device has in global memory alone.
ON_DEVICE constexpr bool in_shared(int f) { return f < 4 || f >= 10; }
template <class T>
ON_DEVICE T low(const Words& x) {
  T v;
  memcpy((void*)&v, &x, sizeof v);
  return v;
}
// One call: the bytes that the function gives.
ON_CALL inline Words called(int f, Words* word, const Input& in) {
  Words before = {{0, 0}};
  int k = 0;
#define CALL(name, T, e)                                               \
  if (f == k++) {                                                      \
    T* const at = (T*)word;                                            \
    const T value = low<T>(in.value), compare = low<T>(in.compare);    \
    (void)compare;                                                     \
    const T old = e;                                                   \
    memcpy(&before, &old, sizeof old);                                 \
    return before;                                                     \
  }
  CALLS
#undef CALL
  return before;
}
#define CALL(name, T, e) #name " " #T,
#define NAMES CALLS
