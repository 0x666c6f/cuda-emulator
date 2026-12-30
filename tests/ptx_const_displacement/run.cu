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
constexpr unsigned rows = 8, threads = 32;
struct alignas(32) Tile { uint8_t bytes[96]; };
struct Record { uint8_t bytes[32]; };
#ifdef __CUDACC__
__constant__ __align__(32) Tile symbols[rows];
#else
alignas(32) static Tile symbols[rows];
#endif

DEVICE Record access(uint64_t offset, unsigned slot, int fault) {
  Record out{};
  switch (slot) {
#include "forms.inc"
  }
  return out;
}

DEVICE void evaluate(Record* out, int fault) {
  const unsigned row = threadIdx.x, slot = blockIdx.x;
  if (row >= rows) return;
#ifndef __CUDACC__
  const emu::ptx::Region guard(emu::ptx::Space::constant, symbols, sizeof(symbols), 0x2000);
#endif
  const auto raw = uint64_t(uintptr_t(symbols[row].bytes + 32));
  uint64_t offset;
  asm("cvta.to.const.u64 %0, %1;" : "=l"(offset) : "l"(raw));
  out[slot * rows + row] = access(offset, slot, fault);
}

#ifdef __CUDACC__
__global__ void kernel(Record* out) { evaluate(out, 0); }
#else
void trap(int which) {
  const auto space = which == 3 ? emu::ptx::Space::global : emu::ptx::Space::constant;
  const emu::ptx::Region guard(space, symbols, sizeof(symbols) - 8, which == 3 ? 0 : 0x2000);
  uint64_t address = which == 1 ? 0x2021 : which == 2 ? 0x2000 + sizeof(symbols) - 16 :
                                                               uintptr_t(symbols);
  const uint64_t base = address + 17;
  uint64_t a, b;
  asm volatile("ld.const.v2.b64 {%0, %1}, [%2+-0x11];"
               : "=l"(a), "=l"(b) : "l"(base) : "memory");
}
#endif

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  Tile memory[rows];
  for (unsigned row = 0; row < rows; ++row)
    for (unsigned i = 0; i < sizeof(Tile); ++i)
      memory[row].bytes[i] = uint8_t(0x87 + 37 * row + 13 * i + (i >> 2));
  std::vector<Record> out(cases * rows);
#ifdef __CUDACC__
  Record* dst = nullptr;
  const size_t bytes = out.size() * sizeof(Record);
  if (cudaMalloc(&dst, bytes) != cudaSuccess ||
      cudaMemcpyToSymbol(symbols, memory, sizeof(memory)) != cudaSuccess) return 3;
  kernel<<<cases, threads>>>(dst);
  if (cudaDeviceSynchronize() != cudaSuccess ||
      cudaMemcpy(out.data(), dst, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaFree(dst) != cudaSuccess) return 4;
#else
  memcpy(symbols, memory, sizeof(memory));
  alignas(128) static uint8_t shared[4096];
  emu::shared_region(shared, sizeof(shared));
  const int failure = argc == 3 && strncmp(argv[2], "trap", 4) == 0 ? argv[2][4] - '0' : 0;
  const int fault = argc == 3 && strncmp(argv[2], "fault", 5) == 0 ? argv[2][5] - '0' : 0;
  emu::run_grid(dim3(failure ? 1 : cases), dim3(threads), 0, [&] {
    if (failure) trap(failure);
    else evaluate(out.data(), fault);
  });
#endif
  auto* file = std::fopen(argv[1], "wb");
  if (!file) return 5;
  const auto count = std::fwrite(out.data(), sizeof(Record), out.size(), file);
  const int status = std::fclose(file);
  return count == out.size() && status == 0 ? 0 : 6;
}
