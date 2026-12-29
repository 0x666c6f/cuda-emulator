// SPDX-License-Identifier: Apache-2.0
// Device bodies are supplied unchanged by production.py from a pinned, external source tree.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#define CUDA_EMU_MAKE_UINT4
#include "launch_ex.h"
#include "ptx_traps.h"
#endif
#include "common.cuh"
#ifndef __CUDACC__
// Only enable dimension macros after the launch configuration in common.cuh.
#include "cuda_builtins.h"
#endif
#include "k03_linear.cuh"
#include "fp8.cuh"
#include "kernels.inc"

using U = uint32_t;
using BF = uint16_t;
using Words = std::vector<U>;
#ifdef __CUDACC__
static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(status));
    std::exit(3);
  }
}
#else
namespace {
alignas(128) thread_local U smem[6000];
alignas(128) thread_local uint8_t sm[65536];
}
#endif

static void save(const char* name, const Words& data) {
  FILE* f = fopen(name, "wb");
  if (!f || fwrite(data.data(), sizeof(U), data.size(), f) != data.size() || fclose(f)) std::exit(2);
}

constexpr U experts = 512, dim = 3072, batch = 11, rows_total = 35;
int main() {
  constexpr U weight_words = experts * dim / 2;
  Words in(weight_words + rows_total * dim / 2);
  U seed = 0x9ca518;
  for (auto& pair : in) {
    seed = seed * 1664525u + 1013904223u;
    pair = 0x3c003c00u | (seed & 0x83ff83ffu);
  }
  // Special activations only in the extra rows for quantization. The other
  // three kernels receive normal BF16 of both signs over eight binades.
  const U tail = weight_words + batch * dim / 2;
  for (U j = tail; j < in.size(); ++j) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    in[j] = seed;
  }
  constexpr U edges[] = {0, 0x80000000u, 0x7f80ff80u, 0x7fc17f81u, 0x00018001u, 0x7f7fff7fu};
  for (U j = 0; j < 6; ++j)
    for (U i = 0; i < dim / 2; ++i) in[tail + j * dim / 2 + i] = edges[j];
  save("production.in", in);
  const U n_quant = rows_total * fp8::act_stride(dim) / 4;
  Words out(experts * (1 + 2 * batch + 1) + n_quant, 0xcdcdcdcdu);
#ifdef __CUDACC__
  cudaDeviceProp dev{};
  check(cudaGetDeviceProperties(&dev, 0));
  printf("%s sm_%d%d runtime %d\n", dev.name, dev.major, dev.minor, CUDART_VERSION);
  if (!strstr(dev.name, "GB10") || dev.major != 12 || dev.minor != 1) return 4;
  U *x, *y;
  check(cudaMalloc(&x, in.size() * sizeof(U)));
  check(cudaMalloc(&y, out.size() * sizeof(U)));
  check(cudaMemcpy(x, in.data(), in.size() * sizeof(U), cudaMemcpyHostToDevice));
  check(cudaMemset(y, 0xcd, out.size() * sizeof(U)));
#else
  U *x = in.data(), *y = out.data();
  emu::weights(x, weight_words * sizeof(U));
  emu::shared_region(smem, sizeof smem);
#endif
  LinP p{};
  p.w = reinterpret_cast<const uint8_t*>(x);
  p.x = reinterpret_cast<const BF*>(x + weight_words);
  p.y = y;
  p.n = experts;
  p.k = dim;
  p.m = 1;
  RouterP r{};
  r.gate = reinterpret_cast<const BF*>(x);
  r.x = p.x;
  r.e = experts;
  r.d = dim;
  r.rows = batch;
  r.wide = 1;
  r.logits = reinterpret_cast<float*>(y + experts);
  QuantP q{x + weight_words, reinterpret_cast<uint8_t*>(y + out.size() - n_quant), rows_total, dim / 2};
  RouterP end = r, single = r, all = r;
  end.x += 8 * dim;
  end.logits += 8 * experts;
  single.logits += batch * experts;
  all.logits += (batch + 1) * experts;
  const dim3 grid(experts / 32, (batch + 7) / 8);
#ifdef __CUDACC__
  k_linear_gate_bf16<<<experts / 16, 128, kGateSmem>>>(p);
  check(cudaGetLastError());
  k_router_gate<8, 6><<<experts / 4, 128>>>(r, 8);
  check(cudaGetLastError());
  k_router_gate<3, 12><<<experts / 4, 128>>>(end, 3);
  check(cudaGetLastError());
  k_router_gate<1, 12><<<experts / 4, 128>>>(single, 1);
  check(cudaGetLastError());
  k_router_gate_rows<<<grid, 512, 8 * dim * 2>>>(all);
  check(cudaGetLastError());
  k_fp8_quant<<<3, 256>>>(q);
  check(cudaGetLastError());
  check(cudaMemcpy(out.data(), y, out.size() * sizeof(U), cudaMemcpyDeviceToHost));
  check(cudaFree(x));
  check(cudaFree(y));
#else
  emu::run_grid(experts / 16, 128, kGateSmem, [&] { k_linear_gate_bf16(p); });
  emu::run_grid(experts / 4, 128, 0, [&] { k_router_gate<8, 6>(r, 8); });
  emu::run_grid(experts / 4, 128, 0, [&] { k_router_gate<3, 12>(end, 3); });
  emu::run_grid(experts / 4, 128, 0, [&] { k_router_gate<1, 12>(single, 1); });
  emu::shared_region(sm, sizeof sm);
  emu::run_grid(grid, 512, 8 * dim * 2, [&] { k_router_gate_rows(all); });
  emu::run_grid(3, 256, 0, [&] { k_fp8_quant(q); });
#endif
  save("production.out", out);
  const U* first = out.data() + experts;
  if (memcmp(first, first + batch * experts, experts * sizeof(U)) ||
      memcmp(first, first + (batch + 1) * experts, batch * experts * sizeof(U))) return 5;
  return 0;
}
