// SPDX-License-Identifier: Apache-2.0
// Every function of emu/atomics.h, called once on a word of its own. The same text is compiled against the emulator and, in device.cu, by nvcc for the GPU.
#pragma once
#include <stdint.h>
#include <string.h>

struct Input {
  uint64_t word, value, compare;
};
inline uint64_t mixed(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
// Edges of integers, of float and of double against each other: zeros, the least and the largest numbers, infinities and NaNs of both kinds and signs.
inline uint64_t edge(uint32_t i) {
  const uint64_t e[] = {0, 1, 2, 0xFFFFFFFF, 0x7FFFFFFF, 0x80000000, 0x80000001, 0x007FFFFF, 0x00800000, 0x00800001, 0x807FFFFF, 0x80800000, 0x3F800000, 0xBF800000, 0x7F7FFFFF, 0xFF7FFFFF,
                        0x7F800000, 0xFF800000, 0x7F800001, 0xFFC12345, 0x73000000, 0x33800000, 0xFFFFFFFFFFFFFFFF, 0x7FFFFFFFFFFFFFFF, 0x8000000000000000, 0x8000000000000001,
                        0x000FFFFFFFFFFFFF, 0x0010000000000000, 0x800FFFFFFFFFFFFF, 0x8010000000000000, 0x3FF0000000000000, 0xBFF0000000000000, 0x7FEFFFFFFFFFFFFF, 0xFFEFFFFFFFFFFFFF,
                        0x7FF0000000000000, 0xFFF0000000000000, 0x7FF0000000000001, 0xFFF8123456789ABC, 0x7FE0000000000000, 0x3CA0000000000000, 0x100000000, 0xFFFF, 0x3400000000800000, 0xB400000080800001};
  return e[i % 44];
}
// All pairs of edges, then random words, some of them near each other, small, or of a near exponent and the other sign.
inline Input input(uint64_t i) {
  const uint64_t u = mixed(i * 3 + 1), v = mixed(i * 3 + 2), w = mixed(i * 3 + 3);
  if (i < 44 * 44) return {edge(uint32_t(i)), edge(uint32_t(i / 44)), i % 3 ? edge(uint32_t(i)) : edge(uint32_t(i / 44 + 1))};
  Input in = {u, v, w % 2 ? u : w};
  if (i % 8 == 1) in.value = u + (v % 5) - 2;
  if (i % 8 == 2) in.word &= 0xFF, in.value &= 0xFF, in.compare = w % 2 ? in.word : w & 0xFF;
  if (i % 8 == 3) in.value = u ^ 0x8000000080000000ull ^ (v & 0x0010000000800000ull) ^ (w & 0xF);
  if (i % 8 == 4) in.word &= 0x801FFFFF80FFFFFFull, in.value &= 0x801FFFFF80FFFFFFull;  // sums of subnormal and of the least normal numbers
  if (i % 8 == 5) in.value = (u & 0x7FF000007F800000ull) + (v & 0x803FFFFF81FFFFFFull);
  return in;
}

#define SCOPES(f, T) ONE(f, T) ONE(f##_block, T) ONE(f##_system, T)
#define CASES3(T) TWO(atomicCAS, T) TWO(atomicCAS_block, T) TWO(atomicCAS_system, T)
#define WIDE unsigned long long
#define LONG long long
#define EACH(T) SCOPES(atomicMin, T) SCOPES(atomicMax, T) SCOPES(atomicAnd, T) SCOPES(atomicOr, T) SCOPES(atomicXor, T)
#define CALLS                                                                                                                  \
  SCOPES(atomicAdd, int) SCOPES(atomicAdd, unsigned) SCOPES(atomicAdd, WIDE) SCOPES(atomicAdd, float) SCOPES(atomicAdd, double) \
  SCOPES(atomicSub, int) SCOPES(atomicSub, unsigned)                                                                           \
  SCOPES(atomicExch, int) SCOPES(atomicExch, unsigned) SCOPES(atomicExch, WIDE) SCOPES(atomicExch, float)                      \
  EACH(int) EACH(unsigned) EACH(LONG) EACH(WIDE)                                                                               \
  SCOPES(atomicInc, unsigned) SCOPES(atomicDec, unsigned)                                                                      \
  CASES3(int) CASES3(unsigned) CASES3(WIDE) TWO(atomicCAS, unsigned short)
#define ONE(f, T) CALL(f, T, f(at, value))
#define TWO(f, T) CALL(f, T, f(at, compare, value))

#ifdef __CUDACC__
#define ON_DEVICE __device__
#else
#define ON_DEVICE
#endif
template <class T>
ON_DEVICE T low(uint64_t x) {
  T v;
  memcpy(&v, &x, sizeof v);
  return v;
}
// One call: the word before, as the function gives it, and the word behind, all 8 bytes of it.
ON_DEVICE inline uint64_t called(int f, uint64_t* word, const Input& in) {
  uint64_t before = 0;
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
  return ~before;
}
#define CALL(name, T, e) #name " " #T,
#define NAMES CALLS
