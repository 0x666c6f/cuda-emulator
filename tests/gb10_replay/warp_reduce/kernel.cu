// __reduce_{and,or,min,max}_sync of sm_80_rt.h, in source for CUDA alone. A case is one warp: a word and a mask for each lane, and mask 0 for a lane that takes no part.
// All lanes of a mask give that same mask, so every call is one that CUDA allows. device.cu runs it on a GB10 and check.cpp in the emulator.
#include <stdint.h>

#include <type_traits>

#define DECLARATIONS(X) \
  X(and_u32, unsigned, __reduce_and_sync) X(or_u32, unsigned, __reduce_or_sync) X(min_u32, unsigned, __reduce_min_sync) X(max_u32, unsigned, __reduce_max_sync) X(min_s32, int, __reduce_min_sync) X(max_s32, int, __reduce_max_sync)

// Controls. OPERAND: the lowest lane of each group gives its word with all bits turned. MASK: each group of more than one lane goes without its highest lane, which then takes no part. SIGN: the other type.
#ifndef FAULT
#define FAULT 0
#endif
enum { NONE, OPERAND, MASK, SIGN };
template <class T> struct Other { typedef int type; };
template <> struct Other<int> { typedef unsigned type; };

__global__ void reduce(const unsigned* words, const unsigned* masks, unsigned* out) {
  const int me = blockIdx.x * blockDim.x + threadIdx.x, threads = gridDim.x * blockDim.x, lane = threadIdx.x & 31;
  unsigned word = words[me], mask = masks[me];
  if (FAULT == OPERAND && mask && !(mask & ((1u << lane) - 1))) word = ~word;
  if (FAULT == MASK && (mask & (mask - 1))) {
    unsigned top = mask;
    while (top & (top - 1)) top &= top - 1;
    mask = top == 1u << lane ? 0 : mask & ~top;
  }
  int number = 0;
#define CASE(name, T, function)                                                                                   \
  if (mask) {                                                                                                     \
    static_assert(std::is_same<decltype(function(mask, T(word))), T>::value, "another result type than declared"); \
    out[number * threads + me] = FAULT == SIGN ? unsigned(function(mask, typename_other(T)(word))) : unsigned(function(mask, T(word))); \
  }                                                                                                               \
  number++;                                                                                                       \
  __syncthreads();
#define typename_other(T) Other<T>::type
  DECLARATIONS(CASE)
}
