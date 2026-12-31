// SPDX-License-Identifier: Apache-2.0
// The words of kernel.cu on stdout.
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <utility>
#include <vector>
#ifdef CUDA_EMU_NVCC
#ifdef CUDA_EMU_SHARED_RACES
#include "shared_races.h"
#endif
alignas(128) static thread_local unsigned char room[128 * 48 + 4096];
#endif
#include "kernel.cu"

constexpr size_t kValues = size_t(TYPES) * OPS * 2 * BLOCKS * THREADS * WORDS, kOrders = size_t(OPS) * 30 * 2 * FEW * WORDS;
#ifdef CUDA_EMU_NVCC
#define LAUNCH(blocks, threads, shared, kernel, ...) emu::run_grid(blocks, threads, shared, [&] { kernel(__VA_ARGS__); })
#else
#define LAUNCH(blocks, threads, shared, kernel, ...) kernel<<<blocks, threads, shared>>>(__VA_ARGS__)
#endif
template <int... N> void all_types(uint64_t* memory, uint64_t* out, std::integer_sequence<int, N...>) { (LAUNCH(BLOCKS, THREADS, SMEM, values<N>, memory, out), ...); }
template <int... F> void all_orders(uint64_t* memory, uint64_t* out, std::integer_sequence<int, F...>) { (LAUNCH(1, FEW, SMEM, ordered<F>, memory, out), ...); }

int main() {
  constexpr size_t kOut = 8 * (kValues + kOrders), kMemory = 48 * BLOCKS * THREADS, kSpace = kOut + kMemory + sizeof(Common) + sizeof(Pairs) + 16;
  std::vector<uint64_t> host(kOut / 8);
  Common common{};
  common.wide = (Big)41, common.fp64 = 1.0, common.fp32 = 3.0f, common.low = 1 << 30, common.bits = ~0u;
  unsigned wrong = 0, both = 0;
  static Pairs pairs{};
#ifdef CUDA_EMU_NVCC
  std::vector<Big> space(kSpace / 16 + 1);
  unsigned char* const device = (unsigned char*)space.data();
  emu::shared_region(room, sizeof room);
#ifdef CUDA_EMU_SHARED_RACES
  emu::register_global_memory(device, kSpace);
#endif
  const auto to = [](void* d, const void* s, size_t n) { memcpy(d, s, n); };
  const auto from = to;
#else
  unsigned char* device;
  if (cudaMalloc(&device, kSpace) != cudaSuccess) return 3;
  const auto to = [](void* d, const void* s, size_t n) { if (cudaMemcpy(d, s, n, cudaMemcpyHostToDevice) != cudaSuccess) exit(4); };
  const auto from = [](void* d, const void* s, size_t n) { if (cudaMemcpy(d, s, n, cudaMemcpyDeviceToHost) != cudaSuccess) exit(5); };
#endif
  uint64_t *const out = (uint64_t*)device, *const memory = out + kOut / 8;
  Common* const c = (Common*)(device + kOut + kMemory);
  Pairs* const p = (Pairs*)(c + 1);
  unsigned* const w = (unsigned*)(p + 1);
  to(c, &common, sizeof common), to(p, &pairs, sizeof pairs), to(w, &wrong, sizeof wrong);
  all_types(memory, out, std::make_integer_sequence<int, TYPES>());
#ifndef WITHOUT_ORDERS  // check.py falsify leaves them out, and they stay 0
  all_orders(memory, out + kValues, std::make_integer_sequence<int, OPS>());
#endif
  LAUNCH(BLOCKS, THREADS, 0, together, c);
  LAUNCH(2, THREADS, 0, messages, p, w);
  from(host.data(), out, kOut), from(&common, c, sizeof common), from(&pairs, p, sizeof pairs), from(&wrong, w, sizeof wrong);
  for (int t = 0; t < THREADS; ++t) both += pairs.left[t] == 2 && pairs.right[t] == 2;
  common.wrong = wrong + 1000 * both;
  fwrite(host.data(), 8, host.size(), stdout);
  fwrite(&common, 1, sizeof common, stdout);
  return fflush(stdout) != 0;
}
