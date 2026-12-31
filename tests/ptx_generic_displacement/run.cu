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
static_assert(sizeof(Tile) == 96);

DEVICE uint64_t payload(unsigned row, unsigned slot, unsigned element) {
  return 0x7ff00000800000a5ull ^ (uint64_t(row) << 54) ^ (uint64_t(element) << 41)
       ^ (uint64_t(slot) * 317 + uint64_t(row) * 29 + uint64_t(element) * 97);
}

template <class T>
DEVICE T from_bits(uint64_t value) {
  T result;
  memcpy(&result, &value, sizeof(result));
  return result;
}

DEVICE Tile access(Tile& tile, unsigned row, unsigned slot, int fault) {
  Tile out{};
  switch (slot) {
#include "forms.inc"
  }
  return out;
}

DEVICE void evaluate(Tile* memory, Tile* out, Tile* shared, int fault) {
  const unsigned row = threadIdx.x, slot = blockIdx.x;
  if (row >= rows) return;
  const unsigned index = slot * rows + row;
  Tile local = memory[index];
  // Each pair of signed-address cases carries the same space restriction.
  const unsigned storage = row % 3;
  Tile* tile = storage == 1 ? &shared[row] : storage == 2 ? &local : &memory[index];
  switch (slot) {
#include "wide.inc"
  default: break;
  }
  if (tile == &shared[row]) *tile = memory[index];
#ifndef __CUDACC__
  if (tile == &memory[index]) {
    const emu::ptx::Region binding(emu::ptx::Space::global, tile, sizeof(Tile));
    out[index] = access(*tile, row, slot, fault);
    return;
  }
#endif
  out[index] = access(*tile, row, slot, fault);
}

#ifdef __CUDACC__
__global__ void kernel(Tile* memory, Tile* out) {
  extern __shared__ __align__(32) uint8_t shared[];
  evaluate(memory, out, reinterpret_cast<Tile*>(shared), 0);
}
#else
void trap(Tile* memory, int which) {
  alignas(32) Tile lane{};
  const auto space = which == 3 ? emu::ptx::Space::constant : emu::ptx::Space::global;
  const emu::ptx::Region binding(space, memory, which == 2 ? 80 : sizeof(Tile));
  uint64_t address = which == 1 ? uintptr_t(memory->bytes + 33) :
                     which == 4 ? uintptr_t(lane.bytes + 32) : uintptr_t(memory->bytes + 64);
  const uint64_t base = address + 17, data = 0x91263487cbd172f5ull;
  asm volatile("st.v4.b64 [%0+-0x11], {%1,%1,%1,%1};" :: "l"(base), "l"(data) : "memory");
}
#endif

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  std::vector<Tile> memory(cases * rows), out(cases * rows);
  for (unsigned index = 0; index < memory.size(); ++index)
    for (unsigned i = 0; i < sizeof(Tile); ++i)
      memory[index].bytes[i] = uint8_t(0x87 + 37 * index + 13 * i + (i >> 2));
#ifdef __CUDACC__
  Tile *src = nullptr, *dst = nullptr;
  const size_t bytes = memory.size() * sizeof(Tile);
  if (cudaMalloc(&src, bytes) != cudaSuccess || cudaMalloc(&dst, bytes) != cudaSuccess ||
      cudaMemcpy(src, memory.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) return 3;
  kernel<<<cases, threads, rows * sizeof(Tile)>>>(src, dst);
  if (cudaDeviceSynchronize() != cudaSuccess ||
      cudaMemcpy(out.data(), dst, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaFree(src) != cudaSuccess || cudaFree(dst) != cudaSuccess) return 4;
#else
  alignas(128) static uint8_t shared[4096 + rows * sizeof(Tile)];
  emu::shared_region(shared, sizeof(shared));
  const int failure = argc == 3 && strncmp(argv[2], "trap", 4) == 0 ? argv[2][4] - '0' : 0;
  const int fault = argc == 3 && strncmp(argv[2], "fault", 5) == 0 ? argv[2][5] - '0' : 0;
  emu::run_grid(dim3(failure ? 1 : cases), dim3(threads), rows * sizeof(Tile), [&] {
    if (failure) trap(memory.data(), failure);
    else evaluate(memory.data(), out.data(), reinterpret_cast<Tile*>(emu::B.sm), fault);
  });
#endif
  auto* file = std::fopen(argv[1], "wb");
  if (!file) return 5;
  const auto count = std::fwrite(out.data(), sizeof(Tile), out.size(), file);
  const int status = std::fclose(file);
  return count == out.size() && status == 0 ? 0 : 6;
}
