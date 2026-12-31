// SPDX-License-Identifier: Apache-2.0
// Constant memory and __grid_constant__ parameters by their addresses, in one file for nvcc and for the emulator: in which memory each is, its number, and the way back. The words go to stdout.
// With WRONG_SPACE each question is about a copy of the object in the lane's own variables: the control.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <vector>
#ifdef CUDA_EMU_NVCC
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif
alignas(128) static thread_local unsigned char room[8192];
#endif

struct Odd { char c[3]; };
struct Mixed { double second; short third[3]; char first, last; };  // no byte of any of these is padding
struct __align__(32) Wide { uint32_t at[8]; };
template <class A, int N> struct Pair { A a[N], tail; };

__constant__ char one = 'a';
__constant__ double doubles[3] = {1.5, -2.25, 1e30};
__constant__ const Odd odd[5] = {{{1, 2, 3}}, {{4, 5, 6}}, {{7, 8, 9}}, {{10, 11, 12}}, {{13, 14, 15}}};
static __constant__ short few[] = {-1, 300, -5}, more = 77;
namespace inner {
__constant__ Mixed mixed = {0.125, {5, 6, 7}, 'x', 'y'};
namespace {
const __constant__ Wide wide = {{1, 2, 3, 4, 5, 6, 7, 8}};
}
namespace deeper { __constant__ short deep = 5; }
}  // namespace inner
__constant__ uint16_t late[7] = {9, 8, 7, 6, 5, 4, 3};
__constant__ Pair<int, 3> pair = {{31, 32, 33}, 34};
__device__ int elsewhere[4] = {1, 2, 3, 4};

enum { WORDS = 8, THREADS = 64, OBJECTS = 10 + 3 + 2 };  // of the constants, of the first kernel and of the second
__device__ inline uint32_t flags(const void* p) { return __isConstant(p) | __isGridConstant(p) << 4 | __isGlobal(p) << 8 | __isShared(p) << 12 | __isLocal(p) << 16; }

// Each lane takes its own byte of the object. A number is asked for only where the address is in that memory, as nothing says what it would be elsewhere.
template <bool Grid, class T>
__device__ void about(const T& object, uint32_t* out, int which) {
  const int at = threadIdx.x % sizeof(T);
  uint32_t* const o = out + (which * THREADS + threadIdx.x) * WORDS;
  const unsigned char* const start = (const unsigned char*)&object;
#ifdef WRONG_SPACE
  unsigned char own[sizeof(T)];
  memcpy(own, start, sizeof own);
  o[0] = flags(own + at), o[5] = own[at];
#else
  o[0] = flags(start + at);
  const size_t number = Grid ? __cvta_generic_to_grid_constant(start + at) : __cvta_generic_to_constant(start + at);
  const size_t first = Grid ? __cvta_generic_to_grid_constant(start) : __cvta_generic_to_constant(start);
  o[1] = (uint32_t)number;
  o[2] = (uint32_t)(number >> 32);
  o[3] = (uint32_t)first;
  const unsigned char* const back = (const unsigned char*)(Grid ? __cvta_grid_constant_to_generic(number) : __cvta_constant_to_generic(number));
  o[4] = back == start + at;
  o[5] = *back;
  const unsigned char* const from_first = (const unsigned char*)(Grid ? __cvta_grid_constant_to_generic(first + sizeof(T) - 1) : __cvta_constant_to_generic(first + sizeof(T) - 1));
  o[6] = *from_first;
  o[7] = Grid ? __cvta_global_to_generic(__cvta_generic_to_global(start + at)) == (const void*)(start + at) : 1;
#endif
}

__global__ void constants(uint32_t* out) {
  about<false>(one, out, 0);
  about<false>(doubles, out, 1);
  about<false>(odd, out, 2);
  about<false>(few, out, 3);
  about<false>(more, out, 4);
  about<false>(inner::mixed, out, 5);
  about<false>(inner::wide, out, 6);
  about<false>(late, out, 7);
  about<false>(pair, out, 8);
  about<false>(inner::deeper::deep, out, 9);
}
// The plain parameters and other memories are asked for their flags alone.
__global__ void grid(char a, const Mixed __grid_constant__ mixed, const short b, const __grid_constant__ Odd odd_one, const Pair<short, 5> __grid_constant__ last, uint32_t* out, uint32_t* others) {
  about<true>(mixed, out, 10);
  about<true>(odd_one, out, 11);
  about<true>(last, out, 12);
  __shared__ int together;
  int own = b;
  uint32_t* const o = others + threadIdx.x * 6;
  o[0] = flags(&b), o[1] = flags(&own), o[2] = flags(&together), o[3] = flags(out), o[4] = flags(&elsewhere[threadIdx.x % 4]), o[5] = flags(&a) + (a == 'q' && own == -9 ? 0 : 1u << 31);
}
template <class T, int N>
__global__ void of_a_template(uint32_t* out, const T __grid_constant__ value, const __grid_constant__ Pair<T, N> two);
template <class T, int N>
__global__ void of_a_template(uint32_t* out, const T __grid_constant__ value, const __grid_constant__ Pair<T, N> two) {
  about<true>(value, out, 13);
  about<true>(two, out, 14);
}

int main() {
  constexpr size_t words = OBJECTS * THREADS * WORDS, all = words + 6 * THREADS;
  std::vector<uint32_t> host(all);
  const Mixed m = {3.5, {-1, 2, -3}, 'm', 'n'};
  const Odd odd_one = {{21, 22, 23}};
  const Pair<short, 5> last = {{1, 2, 3, 4, 500}, 600};
  const Pair<long long, 2> two = {{1ll << 40, -7}, 8};
#ifdef CUDA_EMU_NVCC
  uint32_t* const out = host.data();
  emu::shared_region(room, sizeof room);
#ifdef CUDA_EMU_SHARED_RACES
  emu::register_global_memory(out, 4 * all);
#endif
  emu::run_grid(1, THREADS, 0, [&] { constants(out); });
  emu::run_grid(1, THREADS, 0, [&] { grid('q', m, -9, odd_one, last, out, out + words); });
  emu::run_grid(1, THREADS, 0, [&] { of_a_template<long long, 2>(out, 0x1122334455667788ll, two); });
#else
  uint32_t* out;
  if (cudaMalloc(&out, 4 * all) != cudaSuccess || cudaMemset(out, 0, 4 * all) != cudaSuccess) return 3;
  constants<<<1, THREADS>>>(out);
  grid<<<1, THREADS>>>('q', m, -9, odd_one, last, out, out + words);
  of_a_template<long long, 2><<<1, THREADS>>>(out, 0x1122334455667788ll, two);
  if (cudaMemcpy(host.data(), out, 4 * all, cudaMemcpyDeviceToHost) != cudaSuccess) return 4;
#endif
  fwrite(host.data(), 4, all, stdout);
  return fflush(stdout) != 0;
}
