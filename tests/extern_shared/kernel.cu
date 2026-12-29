// SPDX-License-Identifier: Apache-2.0
// The shared memory of a launch, named in every way. nvcc and g++ -include nvcc.h take this file as it is.
#include <stdint.h>

extern __shared__ uint32_t of_the_file[];
namespace inner {
extern __shared__ float of_a_namespace[];
}
namespace {
extern __shared__ unsigned long long of_no_name[];
}
struct Pair {
  uint32_t low, high;
};

__device__ __forceinline__ uint32_t mix(uint32_t x) {
  x = (x ^ (x >> 15)) * 0x2C1B3C6Du;
  x = (x ^ (x >> 12)) * 0x297A2D39u;
  return x ^ (x >> 15);
}

// Every thread reads what the thread at the other end of the block wrote.
__global__ void words(uint32_t* out, uint32_t rounds) {
  const uint32_t me = blockIdx.x * blockDim.x + threadIdx.x, other = blockDim.x - 1 - threadIdx.x;
  uint32_t x = mix(me + 1);
  for (uint32_t r = 0; r < rounds; ++r) {
    of_the_file[threadIdx.x] = x;
    __syncthreads();
    x = mix(x + of_the_file[other] + r);
    __syncthreads();
  }
  out[me] = x;
}

__global__ void bytes(uint32_t* out, uint32_t each) {
  extern __shared__ __align__(16) uint8_t of_a_kernel[];
  const uint32_t me = blockIdx.x * blockDim.x + threadIdx.x, n = each * blockDim.x;
  for (uint32_t k = 0; k < each; ++k) of_a_kernel[threadIdx.x + k * blockDim.x] = uint8_t(mix(me * each + k));
  __syncthreads();
  uint32_t x = uint32_t(uintptr_t(of_a_kernel) & 15u);
  for (uint32_t k = 0; k < each; ++k) x = x * 257u + of_a_kernel[(threadIdx.x * 7 + k * 31) % n];
  out[me] = x;
}

__global__ void floats(uint32_t* out) {
  const uint32_t me = blockIdx.x * blockDim.x + threadIdx.x;
  inner::of_a_namespace[threadIdx.x] = float(mix(me) & 0xFFFFu);
  __syncthreads();
  float sum = 0;
  for (uint32_t k = 0; k <= threadIdx.x % 32u; ++k) sum += inner::of_a_namespace[(threadIdx.x + 32 * k) % blockDim.x];
  out[me] = uint32_t(sum);
}

template <class T>
__global__ void any_type(uint32_t* out) {
  extern __shared__ T of_a_template[];
  const uint32_t me = blockIdx.x * blockDim.x + threadIdx.x, next = (threadIdx.x + 33) % blockDim.x;
  of_a_template[threadIdx.x] = T(mix(me) >> 8);
  __syncthreads();
  out[me] = uint32_t(of_a_template[next]);
}
template __global__ void any_type<double>(uint32_t*);

__global__ void halves(uint32_t* out) {
  extern __shared__ int16_t of_16_bits[];
  const uint32_t me = blockIdx.x * blockDim.x + threadIdx.x, next = (threadIdx.x + 33) % blockDim.x;
  of_16_bits[threadIdx.x] = int16_t(mix(me));
  __syncthreads();
  out[me] = uint32_t(of_16_bits[next]);
}

__global__ void long_words(uint32_t* out) {
  const uint32_t me = blockIdx.x * blockDim.x + threadIdx.x;
  of_no_name[threadIdx.x] = (unsigned long long)mix(me) << 32 | me;
  __syncthreads();
  const unsigned long long x = of_no_name[blockDim.x - 1 - threadIdx.x];
  out[me] = uint32_t(x >> 32) - uint32_t(x);
}

// Next to an array with a size of its own, which is another piece of memory.
__global__ void both(uint32_t* out) {
  __shared__ uint32_t fixed[64];
  extern __shared__ Pair pairs[];
  const uint32_t me = blockIdx.x * blockDim.x + threadIdx.x;
  if (threadIdx.x < 64) fixed[threadIdx.x] = mix(blockIdx.x * 64 + threadIdx.x);
  pairs[threadIdx.x] = {me, ~mix(me)};
  __syncthreads();
  const Pair p = pairs[threadIdx.x ^ 1u];
  out[me] = p.low * 3u + p.high + fixed[(threadIdx.x + 5) % 64];
}
