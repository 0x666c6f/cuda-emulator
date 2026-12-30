// __match_any_sync and __match_all_sync of sm_70_rt.h on their eight types, in source for CUDA alone. A case is one warp: 64 bits and a mask for each lane, and mask 0 for a lane that takes no part.
// All lanes of a mask give that same mask, so every call is one that CUDA allows. device.cu runs it on a GB10 and check.cpp in the emulator.
#include <stdint.h>

#include <type_traits>

typedef unsigned long long word_t;
#define TYPES(X) \
  X(uint, unsigned, unsigned(w)) X(int, int, int(w)) X(ulong, unsigned long, (unsigned long)w) X(long, long, long(w)) X(ulonglong, unsigned long long, w) X(longlong, long long, (long long)w) \
  X(float, float, __uint_as_float(unsigned(w))) X(double, double, __longlong_as_double((long long)w))

// Controls. MASK: each group of more than one lane goes without its highest lane, which then takes no part. ANSWER: thread 1234 turns the bit of its own lane in each mask it got. PREDICATE: it turns the predicate.
// OPERAND: the lowest lane of each group gives other bits.
#ifndef FAULT
#define FAULT 0
#endif
enum { NONE, MASK, ANSWER, PREDICATE, OPERAND };

__global__ void match(const word_t* words, const unsigned* masks, unsigned* out) {
  const int me = blockIdx.x * blockDim.x + threadIdx.x, threads = gridDim.x * blockDim.x, lane = threadIdx.x & 31;
  word_t w = words[me];
  unsigned mask = masks[me];
  if (FAULT == OPERAND && mask && !(mask & ((1u << lane) - 1))) w ^= 0x4000000040ull;
  if (FAULT == MASK && (mask & (mask - 1))) {
    unsigned top = mask;
    while (top & (top - 1)) top &= top - 1;
    mask = top == 1u << lane ? 0 : mask & ~top;
  }
  int column = 0;
#define CASE(name, T, given)                                                                                                     \
  if (mask) {                                                                                                                    \
    int same = 77;                                                                                                               \
    const auto any = __match_any_sync(mask, given);                                                                              \
    const auto all = __match_all_sync(mask, given, &same);                                                                       \
    static_assert(std::is_same<decltype(given), T>::value && std::is_same<decltype(any), const unsigned>::value && std::is_same<decltype(all), const unsigned>::value, "other types than declared"); \
    out[column * threads + me] = any ^ (FAULT == ANSWER && me == 1234 ? 1u << lane : 0);                                         \
    out[(column + 1) * threads + me] = all ^ (FAULT == ANSWER && me == 1234 ? 1u << lane : 0);                                   \
    out[(column + 2) * threads + me] = (same != 0) ^ (FAULT == PREDICATE && me == 1234);                                         \
  }                                                                                                                              \
  column += 3;                                                                                                                   \
  __syncthreads();
  TYPES(CASE)
}
