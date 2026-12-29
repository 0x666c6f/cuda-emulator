// SPDX-License-Identifier: Apache-2.0
// make_float4 and __noinline__ as kernels use them. Both switches are given to the compiler.
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <type_traits>

#include "cuda_builtins.h"

static_assert(sizeof(float4) == 16 && alignof(float4) == 16);
static_assert(offsetof(float4, x) == 0 && offsetof(float4, y) == 4 && offsetof(float4, z) == 8 && offsetof(float4, w) == 12);
static_assert(std::is_same_v<decltype(&make_float4), float4 (*)(float, float, float, float)>);

// The places where a declaration can have the qualifier. verify.py looks for the first one in the program: it stays a function at -O3.
__device__ __noinline__ uint32_t kept_apart(uint32_t v) { return v * 5u + 1u; }
static __device__ __noinline__ uint32_t behind_static(uint32_t v) { return v ^ 0x80000000u; }
__noinline__ __device__ static uint32_t in_front(uint32_t v) { return v + 7u; }
template <uint32_t K>
__device__ __noinline__ uint32_t of_a_template(uint32_t v) { return v ^ K; }
struct Holder {
  __device__ __noinline__ uint32_t member(uint32_t v) const { return v - 3u; }
};

// Zeros, subnormals, infinities, quiet and signaling NaNs of both signs, and words with a different value in each byte
static const uint32_t kWords[16] = {0,          0x80000000, 1,          0x807FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00001,
                                    0x7F800001, 0xFFBFFFFF, 0x7FFFFFFF, 0x01020304, 0x3F800000, 0xBF800001, 0x4B7FFFFF, 0x89ABCDEF};
alignas(128) static uint8_t region[4096];
alignas(16) static uint32_t out[3 * 64][4];
static uint32_t sums[3 * 64];

int main() {
  emu::shared_region(region, sizeof region);
  emu::run_grid(3, 64, 0, [] {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const float4 v = make_float4(__uint_as_float(kWords[i % 16]), __uint_as_float(kWords[(i + 1 + i / 16) % 16]), __uint_as_float(kWords[(i + 5) % 16]),
                                 __uint_as_float(kWords[(3 * i + 11) % 16]));
    *(float4*)out[i] = v;  // an aligned store of 16 bytes, as in the kernels
    __syncthreads();
    sums[i] = Holder().member(of_a_template<0x55u>(in_front(behind_static(kept_apart(i)))));
  });
  int wrong = 0;
  for (uint32_t i = 0; i < 3 * 64; ++i) {
    const uint32_t want[4] = {kWords[i % 16], kWords[(i + 1 + i / 16) % 16], kWords[(i + 5) % 16], kWords[(3 * i + 11) % 16]};
    for (int k = 0; k < 4; ++k)
      if (out[i][k] != want[k]) wrong++, fprintf(stderr, "thread %u field %d: %08x, expected %08x\n", i, k, out[i][k], want[k]);
    const uint32_t sum = ((((i * 5u + 1u) ^ 0x80000000u) + 7u) ^ 0x55u) - 3u;
    if (sums[i] != sum) wrong++, fprintf(stderr, "thread %u: %08x through five functions, expected %08x\n", i, sums[i], sum);
  }
  printf("768 fields and 192 calls through five functions, %d wrong\n", wrong);
  return wrong != 0;
}
