// SPDX-License-Identifier: Apache-2.0
// The number of a place in shared memory itself, and not only distances: how large it is, and what the number of another block means. One file for nvcc and for the emulator.
#include <stdint.h>

#ifdef WRONG_SPACE  // the control: a pointer to shared memory taken as one to global memory
#define NUMBER(p) __cvta_generic_to_global(p)
#define POINTER(n) __cvta_global_to_generic(n)
#else
#define NUMBER(p) __cvta_generic_to_shared(p)
#define POINTER(n) __cvta_shared_to_generic(n)
#endif
#ifndef KNOWN
#define KNOWN(...)
#endif

extern __shared__ __align__(16) unsigned char launch_memory[];
enum { HIGH, START, SAME, OWN, NARROW, ORDER, COLUMNS };

// The first launch leaves the number of each block's memory, of the variable (if there is one) and of the launch.
__global__ void publish(size_t* numbers) {
  if (threadIdx.x) return;
  numbers[2 * blockIdx.x] = 0, numbers[2 * blockIdx.x + 1] = NUMBER(launch_memory);
}
__global__ void publish_with_variable(size_t* numbers) {
  __shared__ __align__(16) unsigned char variable[80];
  KNOWN(variable);
  *(volatile unsigned char*)&variable[threadIdx.x % 80] = 1;
  if (threadIdx.x) return;
  numbers[2 * blockIdx.x] = NUMBER(variable), numbers[2 * blockIdx.x + 1] = NUMBER(launch_memory);
}

// The second one has the numbers that the next block left in the first.
__device__ __forceinline__ void use(const unsigned char* object, size_t other, uint32_t* out) {
  const uint32_t t = threadIdx.x;
  const size_t mine = NUMBER(object + t), start = NUMBER(object);
  out[HIGH] = uint32_t(mine >> 32);
  out[START] = uint32_t(start);
  out[SAME] = other == start;
  out[OWN] = *(const volatile unsigned char*)POINTER(other + t);             // the byte of this block, not of the other one
  out[NARROW] = *(const volatile unsigned char*)POINTER((uint32_t)other + t);
}
__global__ void look(const size_t* numbers, uint32_t* out) {
  const uint32_t t = threadIdx.x;
  *(volatile unsigned char*)&launch_memory[t] = (unsigned char)(t * 7 + blockIdx.x * 31 + 1);
  __syncthreads();
  uint32_t* const o = out + (blockIdx.x * blockDim.x + t) * COLUMNS;
  use(launch_memory, numbers[2 * ((blockIdx.x + 1) % gridDim.x) + 1], o);
  o[ORDER] = 1;
}
__global__ void look_with_variable(const size_t* numbers, uint32_t* out) {
  __shared__ __align__(16) unsigned char variable[80];
  KNOWN(variable);
  const uint32_t t = threadIdx.x, next = 2 * ((blockIdx.x + 1) % gridDim.x);
  *(volatile unsigned char*)&launch_memory[t] = (unsigned char)(t * 7 + blockIdx.x * 31 + 1);
  if (t < 80) *(volatile unsigned char*)&variable[t] = (unsigned char)(t * 5 + blockIdx.x * 29 + 3);
  __syncthreads();
  uint32_t* const o = out + (blockIdx.x * blockDim.x + t) * COLUMNS;
  if (t < 32) use(variable, numbers[next], o);
  else use(launch_memory, numbers[next + 1], o);
  o[ORDER] = NUMBER(launch_memory) >= NUMBER(variable) + sizeof(variable);  // the memory of the launch is behind the variables
}

// In a cluster a block's window begins at its rank times 2^24. A block reads itself by its number, but its peer by the generic pointer: nvcc makes ld.shared of a number that came back, and a GB10 stops at that for a peer.
__global__ void in_cluster(uint32_t* out) {
  const uint32_t t = threadIdx.x, rank = blockIdx.x % 2;
  *(volatile unsigned char*)&launch_memory[t] = (unsigned char)(t * 7 + blockIdx.x * 31 + 1);
  __cluster_barrier_arrive(), __cluster_barrier_wait();
  uint32_t* const o = out + (blockIdx.x * blockDim.x + t) * COLUMNS;
  const size_t own = NUMBER(launch_memory), peer = NUMBER(__cluster_map_shared_rank(launch_memory, rank ^ 1));
  const auto* const there = (const volatile unsigned char*)__cluster_map_shared_rank(launch_memory, rank ^ 1);
  o[HIGH] = uint32_t((own | peer) >> 32);
  o[START] = uint32_t(own);
  o[SAME] = uint32_t(peer);
  o[OWN] = *(const volatile unsigned char*)POINTER(own + t);
  o[NARROW] = there[t];
  o[ORDER] = 1;
  __cluster_barrier_arrive(), __cluster_barrier_wait();
}
