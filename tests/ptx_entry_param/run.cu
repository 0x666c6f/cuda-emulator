// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define DEVICE __device__
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#define DEVICE
#endif

#include "count.inc"
constexpr unsigned rows = 8, tiles = 24;
struct alignas(16) Argument { uint8_t bytes[16 * tiles]; };
struct Record { uint8_t bytes[16]; };

DEVICE Record access(uint64_t offset, unsigned slot) {
  Record out{};
  switch (slot) {
#include "forms.inc"
  }
  return out;
}

DEVICE void evaluate(Record* out, const Argument& arg, int fault) {
  const unsigned row = threadIdx.x, slot = blockIdx.x;
  if (row >= rows) return;
#ifndef __CUDACC__
  const emu::ptx::Region binding(emu::ptx::Space::parameter, &arg, sizeof(arg), 0x2000);
#endif
  unsigned tile = (7 * slot + 5 * row) % tiles;
  if ((fault == 1 && slot == 0) || (fault == 2 && slot == cases - 1)) tile = (tile + 1) % tiles;
  uint64_t address = uintptr_t(arg.bytes + 16 * tile), offset;
  asm("cvta.to.param::entry.u64 %0, %1;" : "=l"(offset) : "l"(address));
  out[slot * rows + row] = access(offset, slot);
}

#ifdef __CUDACC__
__global__ void kernel(Record* out, const __grid_constant__ Argument arg) { evaluate(out, arg, 0); }
#else
void trap(const Argument& arg, int which) {
  using emu::ptx::Region;
  using emu::ptx::Space;
  Region binding(which == 3 ? Space::constant : Space::parameter, &arg, sizeof(arg) - 8, 0x2000);
  uint64_t address = which == 1 ? 0x2001 : which == 2 ? 0x2000 + sizeof(arg) - 16 : 0x2000;
  if (which == 4) address = uintptr_t(&arg);
  uint64_t a, b;
  asm volatile("ld.param::entry.v2.b64 {%0, %1}, [%2];"
               : "=l"(a), "=l"(b) : "l"(address) : "memory");
}
#endif

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  Argument arg;
  for (unsigned i = 0; i < sizeof(arg); ++i)
    arg.bytes[i] = uint8_t(137 + 13 * i + (i >> 2) + 37 * (i / 16));
  std::vector<Record> out(cases * rows);
#ifdef __CUDACC__
  cudaDeviceProp property{};
  if (cudaGetDeviceProperties(&property, 0) != cudaSuccess ||
      !strstr(property.name, "GB10") || property.major != 12 || property.minor != 1) return 3;
  Record* dst = nullptr;
  const size_t bytes = out.size() * sizeof(Record);
  if (cudaMalloc(&dst, bytes) != cudaSuccess) return 3;
  kernel<<<cases, 32>>>(dst, arg);
  if (cudaDeviceSynchronize() != cudaSuccess ||
      cudaMemcpy(out.data(), dst, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaFree(dst) != cudaSuccess) return 4;
#else
  alignas(128) static uint8_t shared[4096];
  emu::shared_region(shared, sizeof(shared));
  const int failure = argc == 3 && strncmp(argv[2], "trap", 4) == 0 ? argv[2][4] - '0' : 0;
  const int fault = argc == 3 && strncmp(argv[2], "fault", 5) == 0 ? argv[2][5] - '0' : 0;
  emu::run_grid(dim3(failure ? 1 : cases), dim3(32), 0, [&] {
    if (failure) trap(arg, failure);
    else evaluate(out.data(), arg, fault);
  });
#endif
  auto* file = std::fopen(argv[1], "wb");
  if (!file) return 5;
  const auto count = std::fwrite(out.data(), sizeof(Record), out.size(), file);
  const int status = std::fclose(file);
  return count == out.size() && status == 0 ? 0 : 6;
}
