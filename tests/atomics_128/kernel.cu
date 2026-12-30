// SPDX-License-Identifier: Apache-2.0
// The atomics of 128 bits in crt/sm_90_rt.h as a kernel may call them, in one file for nvcc and for the emulator: which types they take, what they return, what is stored, and what is beside it.
#include <stdint.h>
#include <type_traits>

struct alignas(16) Plain { uint64_t low, high; };
struct alignas(16) NoDefault {  // cannot be made without values
  uint64_t low, high;
  __device__ NoDefault(uint64_t l, uint64_t h) : low(l), high(h) {}
};
struct alignas(16) OwnAddress {  // & gives no address
  uint64_t low, high;
  __device__ int operator&() const { return 3; }
};
struct Loose { uint64_t low, high; };  // aligned to 8
struct alignas(16) Copies {            // not copied bit by bit
  uint64_t low, high;
  __device__ Copies(const Copies& o) : low(o.low), high(o.high) {}
};
struct alignas(16) Long { uint64_t at[4]; };
#define TAKES(f, ...)                                         \
  template <class T, class = void>                            \
  struct Takes_##f : std::false_type {};                      \
  template <class T>                                          \
  struct Takes_##f<T, std::void_t<decltype(f(__VA_ARGS__))>>  \
      : std::is_same<decltype(f(__VA_ARGS__)), T> {};         \
  static_assert(Takes_##f<Plain>::value == HAS && Takes_##f<NoDefault>::value == HAS && Takes_##f<OwnAddress>::value == HAS && Takes_##f<uint4>::value == HAS && \
                Takes_##f<unsigned __int128>::value == HAS && !Takes_##f<Loose>::value && !Takes_##f<Copies>::value && !Takes_##f<Long>::value, #f);
#ifdef __NV_DISABLE_128_ATOMICS
#define HAS false
#else
#define HAS true
#endif
#define P (T*)nullptr
#define V *(T*)nullptr
TAKES(atomicCAS, P, V, V)
TAKES(atomicCAS_block, P, V, V)
TAKES(atomicCAS_system, P, V, V)
TAKES(atomicExch, P, V)
TAKES(atomicExch_block, P, V)
TAKES(atomicExch_system, P, V)

#ifndef __NV_DISABLE_128_ATOMICS
enum { KINDS = 6, FUNCTIONS = 6, CASES = 6, WORDS = 8, BLOCKS = 2, THREADS = 64, SMEM = THREADS * 48 };
extern __shared__ __align__(16) unsigned char room[];

__device__ inline uint64_t some(uint64_t x) {  // never 0, and the halves of a pair differ
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return (x ^ (x >> 31)) | 1ull;
}
template <class T>
__device__ T made(uint64_t low, uint64_t high) {
  if constexpr (std::is_same_v<T, unsigned __int128>) return (unsigned __int128)high << 64 | low;
  else if constexpr (std::is_same_v<T, uint4>) return make_uint4((unsigned)low, (unsigned)(low >> 32), (unsigned)high, (unsigned)(high >> 32));
  else return T{low, high};
}
template <class T>
__device__ void halves(const T& v, uint64_t* out) {
  if constexpr (std::is_same_v<T, unsigned __int128>) out[0] = (uint64_t)v, out[1] = (uint64_t)(v >> 64);
  else if constexpr (std::is_same_v<T, uint4>) out[0] = v.x | (uint64_t)v.y << 32, out[1] = v.z | (uint64_t)v.w << 32;
  else out[0] = v.low, out[1] = v.high;
}

// By templates for the first five types, by the functions on void* for the last kind.
template <class T, bool Raw>
__device__ void call(int f, uint64_t* word, uint64_t cl, uint64_t ch, uint64_t vl, uint64_t vh, uint64_t* out) {
  T* const p = (T*)word;
  if constexpr (Raw) {
    Plain compare{cl, ch}, value{vl, vh}, old{5, 6};
    if (f == 0) __u128AtomicCAS(p, &compare, &value, &old);
    if (f == 1) __u128AtomicCAS_block(p, &compare, &value, &old);
    if (f == 2) __u128AtomicCAS_system(p, &compare, &value, &old);
    if (f == 3) __u128AtomicExch(p, &value, &old);
    if (f == 4) __u128AtomicExch_block(p, &value, &old);
    if (f == 5) __u128AtomicExch_system(p, &value, &old);
    halves(old, out);
  } else {
    const T compare = made<T>(cl, ch), value = made<T>(vl, vh);
    if (f == 0) halves(atomicCAS(p, compare, value), out);
    if (f == 1) halves(atomicCAS_block(p, compare, value), out);
    if (f == 2) halves(atomicCAS_system(p, compare, value), out);
    if (f == 3) halves(atomicExch(p, value), out);
    if (f == 4) halves(atomicExch_block(p, value), out);
    if (f == 5) halves(atomicExch_system(p, value), out);
  }
}

// Each thread has a word of its own between two guards, in global memory or in shared memory. `which` of the compare: equal, one bit unlike in the low half, one in the high half, the halves
// exchanged, only the low half equal, and only the high one.
template <class T, bool Raw>
__device__ void each(int kind, uint64_t* memory, uint64_t* out) {
  const int t = threadIdx.x, me = blockIdx.x * THREADS + t;
  for (int shared = 0; shared < 2; ++shared)
    for (int f = 0; f < FUNCTIONS; ++f)
      for (int c = 0; c < CASES; ++c) {
        const uint64_t seed = ((((uint64_t)kind * 2 + shared) * FUNCTIONS + f) * CASES + c) * BLOCKS * THREADS + me + 1;
        uint64_t* const cell = shared ? (uint64_t*)room + 6 * t : memory + 6 * me;
        const uint64_t low = some(seed * 8), high = some(seed * 8 + 1), bit = 1ull << (seed * 7 + c) % 64;
        const uint64_t guard[4] = {some(seed * 8 + 2), some(seed * 8 + 3), some(seed * 8 + 4), some(seed * 8 + 5)};
        cell[0] = guard[0], cell[1] = guard[1], cell[2] = low, cell[3] = high, cell[4] = guard[2], cell[5] = guard[3];
        const uint64_t cl = c == 1 ? low ^ bit : c == 3 ? high : c == 5 ? ~low : low, ch = c == 2 ? high ^ bit : c == 3 ? low : c == 4 ? ~high : high;
        uint64_t* const o = out + (seed - 1) * WORDS;
        call<T, Raw>(f, cell + 2, cl, ch, some(seed * 8 + 6), some(seed * 8 + 7), o);
        o[2] = cell[2], o[3] = cell[3];
        o[4] = cell[0] ^ guard[0], o[5] = cell[1] ^ guard[1], o[6] = cell[4] ^ guard[2], o[7] = cell[5] ^ guard[3];
      }
}
__global__ void alone(uint64_t* memory, uint64_t* out) {
  each<Plain, false>(0, memory, out);
  each<NoDefault, false>(1, memory, out);
  each<OwnAddress, false>(2, memory, out);
  each<uint4, false>(3, memory, out);
  each<unsigned __int128, false>(4, memory, out);
  each<Plain, true>(5, memory, out);
}
// All threads count up one word of 128 bits, from near the end of its low half. Some thread gets on at each try, so the limit is for a broken swap alone.
__global__ void together(unsigned __int128* word) {
  unsigned __int128 seen = atomicCAS(word, (unsigned __int128)0, (unsigned __int128)0);
  for (int done = 0, tries = 0; done < 4 && tries < 4096; ++tries) {
    const unsigned __int128 old = atomicCAS(word, seen, seen + 1);
    done += old == seen;
    seen = old == seen ? seen + 1 : old;
  }
}
#endif
