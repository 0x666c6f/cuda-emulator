// SPDX-License-Identifier: Apache-2.0
// What an __nv_atomic compare_exchange leaves in `expected`, for nvcc and for the emulator: all 24 pairs of a success and a failure order, by both functions, on 1 to 16 bytes. The words go to stdout.
// With FORGET the program loses what comes back in `expected`: the control.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <utility>
#include <vector>
#ifdef CUDA_EMU_NVCC
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif
alignas(128) static thread_local unsigned char room[64 * 96 + 4096];
#endif

enum { SIZES = 5, PAIRS = 24, FORMS = 2, PLACES = 4, WORDS = 5, THREADS = 64, SMEM = THREADS * 96, KERNELS = SIZES * PAIRS };
template <int N> struct Type;
template <> struct Type<0> { using T = unsigned char; };
template <> struct Type<1> { using T = unsigned short; };
template <> struct Type<2> { using T = unsigned; };
template <> struct Type<3> { using T = unsigned long long; };
template <> struct Type<4> { using T = unsigned __int128; };
extern __shared__ __align__(16) unsigned char room[];

__device__ inline uint64_t some(uint64_t x) {
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
template <int Form, int O, int L, int S, class T>
__device__ bool swap(T* p, T* expected, T desired) {
#ifdef FORGET
  T copy = *expected;
  expected = &copy;
#endif
  if constexpr (Form) return __nv_atomic_compare_exchange_n(p, expected, desired, true, O, L, S);
  else return __nv_atomic_compare_exchange(p, expected, &desired, false, O, L, S);
}
// `expected` is a variable of the lane, in shared memory, in global memory, or the word itself. A device stores what it found there each time, so the word itself gets its old value back.
template <int N, int Pair, int Form>
__device__ __noinline__ void once(uint64_t* memory, uint64_t* out, int shared, int place, uint64_t seed) {
  using T = typename Type<N>::T;
  constexpr int fail[4] = {__NV_ATOMIC_RELAXED, __NV_ATOMIC_CONSUME, __NV_ATOMIC_ACQUIRE, __NV_ATOMIC_SEQ_CST}, L = fail[Pair % 4];
  constexpr int each = 16 / sizeof(T);
  const int t = threadIdx.x;
  uint64_t *const cell = shared ? (uint64_t*)room + 12 * t : memory + 12 * t, *const other = (place == 1 ? (uint64_t*)room + 12 * t : memory + 12 * t) + 6;
  for (int i = 0; i < 6; ++i) cell[i] = some(seed * 16 + i), other[i] = some(seed * 16 + 6 + i);
  T* const p = (T*)(cell + 2) + t % each;
  T* const e = (T*)(other + 2) + t / 4 % each;
  const unsigned __int128 fresh = (unsigned __int128)some(seed * 16 + 13) << 64 | some(seed * 16 + 12), desired = (unsigned __int128)some(seed * 16 + 15) << 64 | some(seed * 16 + 14);
  // Equal, one bit unlike, any other, and equal.
  T compare = *p, own;
  if (t % 4 == 1) compare ^= (T)1 << some(seed) % (8 * sizeof(T));
  if (t % 4 == 2) compare = (T)fresh;
  own = compare;
  if (place != 3) *e = compare;
  const bool done = swap<Form, Pair / 4, L, (Pair + N) % 5>(p, place == 0 ? &own : place == 3 ? p : e, (T)desired);
  if (place == 0) *e = own;
  int beside = 0;
  for (int i = 0; i < 6; ++i)
    if (i < 2 || i > 3) beside |= (cell[i] != some(seed * 16 + i)) | (other[i] != some(seed * 16 + 6 + i)) * 2;
  out[0] = cell[2], out[1] = cell[3], out[2] = other[2], out[3] = other[3], out[4] = done + 2 * beside;
}
template <int Kernel>
__global__ void swaps(uint64_t* memory, uint64_t* out) {
  for (int i = 0; i < FORMS * PLACES * 2; ++i) {
    const uint64_t at = (uint64_t)(Kernel * FORMS * PLACES * 2 + i) * THREADS + threadIdx.x;
    if (i % 2) once<Kernel / PAIRS, Kernel % PAIRS, 1>(memory, out + at * WORDS, i / 2 % 2, i / 4, at + 1);
    else once<Kernel / PAIRS, Kernel % PAIRS, 0>(memory, out + at * WORDS, i / 2 % 2, i / 4, at + 1);
  }
}

#ifdef CUDA_EMU_NVCC
template <int... K> void all(uint64_t* m, uint64_t* o, std::integer_sequence<int, K...>) { (emu::run_grid(1, THREADS, SMEM, [=] { swaps<K>(m, o); }), ...); }
#else
template <int... K> void all(uint64_t* m, uint64_t* o, std::integer_sequence<int, K...>) { (swaps<K><<<1, THREADS, SMEM>>>(m, o), ...); }
#endif
int main() {
  constexpr size_t kOut = size_t(KERNELS) * FORMS * PLACES * 2 * THREADS * WORDS, kAll = kOut + 12 * THREADS;
  std::vector<uint64_t> host(kOut);
  uint64_t* device;
#ifdef CUDA_EMU_NVCC
  std::vector<unsigned __int128> space(kAll / 2);
  device = (uint64_t*)space.data();
  emu::shared_region(room, sizeof room);
#ifdef CUDA_EMU_SHARED_RACES
  emu::register_global_memory(device, 8 * kAll);
#endif
  all(device + kOut, device, std::make_integer_sequence<int, KERNELS>());
  memcpy(host.data(), device, 8 * kOut);
#else
  if (cudaMalloc(&device, 8 * kAll) != cudaSuccess) return 3;
  all(device + kOut, device, std::make_integer_sequence<int, KERNELS>());
  if (cudaMemcpy(host.data(), device, 8 * kOut, cudaMemcpyDeviceToHost) != cudaSuccess) return 4;
#endif
  fwrite(host.data(), 8, kOut, stdout);
  return fflush(stdout) != 0;
}
