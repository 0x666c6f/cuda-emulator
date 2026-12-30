// SPDX-License-Identifier: Apache-2.0
// From a pointer to the number of its place in a memory and back, and the old names of the votes of a block. nvcc and g++ -include nvcc.h take this file as it is.
// No word here is an address: only distances, equalities, values and answers.
#include <stdint.h>

#ifndef WRONG
#define WRONG 0  // a control: 1 reads the next byte, 2 a vote of one thread is turned round
#endif
struct Mixed { char tag; double value; short tail; };  // 24 bytes with holes
enum { FLAGS, WHOLE, LOW, STEPS, END, READ, WRITTEN, COLUMNS };

// NAME: the memory. NARROW: whether the low 32 bits are enough there on a device. i: the element of the thread, which no other one has. n: the elements of the object.
#define THERE_AND_BACK(NAME, NARROW)                                                                                          \
  template <class T>                                                                                                          \
  __device__ __forceinline__ void NAME(T* object, int i, int n, uint32_t* out) {                                              \
    T* const p = object + i;                                                                                                  \
    const size_t start = __cvta_generic_to_##NAME(object), at = __cvta_generic_to_##NAME(p);                                  \
    out[FLAGS] = __isGlobal(p) | __isShared(p) << 4 | __isLocal(p) << 8 | __isConstant(p) << 12;                              \
    out[WHOLE] = __cvta_##NAME##_to_generic(at) == p && __cvta_##NAME##_to_generic(start) == object;                          \
    out[LOW] = !NARROW || __cvta_##NAME##_to_generic((uint32_t)at) == p;                                                      \
    out[STEPS] = uint32_t(at - start);                                                                                        \
    const size_t end = __cvta_generic_to_##NAME(object + n);                                                                  \
    out[END] = uint32_t(end - at) << 1 | (__cvta_##NAME##_to_generic(end) == object + n);                                     \
    /* Each byte of the element, by the distance in the numbers */                                                            \
    uint32_t sum = 0;                                                                                                         \
    for (unsigned k = 0; k < sizeof(T); ++k)                                                                                  \
      sum = sum * 31u + *(const volatile unsigned char*)__cvta_##NAME##_to_generic(start + i * sizeof(T) + (k + (WRONG == 1)) % sizeof(T)); \
    out[READ] = sum;                                                                                                          \
    volatile unsigned char* const q = (volatile unsigned char*)__cvta_##NAME##_to_generic(at);                                \
    *q = (unsigned char)(sum + 1);                                                                                            \
    out[WRITTEN] = *(const volatile unsigned char*)p;                                                                         \
  }
THERE_AND_BACK(global, false)
THERE_AND_BACK(shared, true)
THERE_AND_BACK(local, true)

template <class T>
__device__ __forceinline__ void fill(T* p, uint32_t seed) {
  for (unsigned k = 0; k < sizeof(T); ++k) ((volatile unsigned char*)p)[k] = (unsigned char)((seed + k) * 0x9E3779B1u >> 24);
}

extern __shared__ __align__(16) unsigned char of_the_launch[];
enum { GLOBAL, SHARED_BYTES, SHARED_MIXED, LAUNCH, LOCAL_WORDS, LOCAL_MIXED, OBJECTS };

__global__ void spaces(uint32_t* out, double* global) {
  __shared__ unsigned char bytes[1024];
  __shared__ Mixed mixed[256];
  uint32_t words[9];
  Mixed own[3];
  const int t = threadIdx.x, n = blockDim.x, me = blockIdx.x * n + t, all = gridDim.x * n;
  uint32_t* const mine = out + me * OBJECTS * COLUMNS;
  fill(global + me, me), fill(bytes + t, me + 1), fill(mixed + t, me + 2), fill((double*)of_the_launch + t, me + 3);
  for (int i = 0; i < 9; ++i) fill(words + i, me + 4 + i);
  for (int i = 0; i < 3; ++i) fill(own + i, me + 5 + i);
  __syncthreads();
  ::global(global, me, all, mine + GLOBAL * COLUMNS);
  shared(bytes, t, 1024, mine + SHARED_BYTES * COLUMNS);
  shared(mixed, t, 256, mine + SHARED_MIXED * COLUMNS);
  shared((double*)of_the_launch, t, n, mine + LAUNCH * COLUMNS);
  local(words, t % 9, 9, mine + LOCAL_WORDS * COLUMNS);
  local(own, t % 3, 3, mine + LOCAL_MIXED * COLUMNS);
}

// A number that thread 0 of the block hands to all others: it is a place of the block, so each comes to the same byte.
__global__ void handed(uint32_t* out) {
  __shared__ size_t number;
  const int t = threadIdx.x, n = blockDim.x;
  of_the_launch[t] = (unsigned char)(t * 7 + blockIdx.x);
  if (t == 0) number = __cvta_generic_to_shared(of_the_launch);
  __syncthreads();
  out[blockIdx.x * n + t] = *(const unsigned char*)__cvta_shared_to_generic(number + (t + 5) % n);
}

/* ---- the votes ---- */

enum { KINDS = 8, VOTES = 6 };
__device__ __forceinline__ bool votes(int kind, int t, int n) {
  const bool yes = kind == 0 ? true : kind == 1 ? false : kind == 2 ? t == 0 : kind == 3 ? t != n - 1 : kind == 4 ? t % 3 == 0 : kind == 5 ? t / 32 == 1 : kind == 6 ? t == n - 1 : t % 32 != 7;
  return yes != (WRONG == 2 && t == 5);
}
__global__ void old_names(uint32_t* out) {
  const int t = threadIdx.x, n = blockDim.x;
  uint32_t* const mine = out + (blockIdx.x * n + t) * KINDS * VOTES;
  for (int kind = 0; kind < KINDS; ++kind) {
    const bool yes = votes((kind + blockIdx.x) % KINDS, t, n);
    uint32_t* const o = mine + kind * VOTES;
    // As a bool, all of these are yes: 0.25 would be 0 as an int, and 256 as a byte.
    o[0] = syncthreads_count(yes ? 0.25f : 0.0f);
    o[1] = syncthreads_and(yes ? 256 << t % 8 : 0);
    o[2] = syncthreads_or(yes ? -1 - t : 0);
    o[3] = __syncthreads_count(yes);
    o[4] = __syncthreads_and(yes) != 0;
    o[5] = __syncthreads_or(yes) != 0;
  }
}
