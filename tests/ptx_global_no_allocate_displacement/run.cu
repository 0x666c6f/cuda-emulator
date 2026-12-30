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

DEVICE Tile access(Tile& tile, unsigned row, unsigned slot, int fault) {
  Tile out{};
  uint64_t policy;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
  switch (slot) {
#include "forms.inc"
  }
  return out;
}

DEVICE void evaluate(Tile* memory, Tile* out, int fault) {
  const unsigned row = threadIdx.x, slot = blockIdx.x;
  if (row < rows) {
    const unsigned index = slot * rows + row;
    out[index] = access(memory[index], row, slot, fault);
  }
}

#ifdef __CUDACC__
__global__ void kernel(Tile* memory, Tile* out) { evaluate(memory, out, 0); }
#else
void trap(Tile* memory, int which) {
  const size_t bound = which == 2 ? 80 : sizeof(Tile);
  const emu::ptx::Region guard(emu::ptx::Space::global, memory, bound);
  const uint64_t address = uintptr_t(memory->bytes) + (which == 1 ? 33 : 64);
  const uint64_t base = address + 33;
  const uint64_t data = 0x91263487cbd172f5ull;
  asm volatile("st.global.L1::no_allocate.v4.b64 [%0+-0x21], {%1, %1, %1, %1};"
               :: "l"(base), "l"(data) : "memory");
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
  kernel<<<cases, threads>>>(src, dst);
  if (cudaDeviceSynchronize() != cudaSuccess ||
      cudaMemcpy(out.data(), dst, bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaFree(src) != cudaSuccess || cudaFree(dst) != cudaSuccess) return 4;
#else
  alignas(128) static uint8_t shared[4096];
  emu::shared_region(shared, sizeof(shared));
  const int failure = argc == 3 && strncmp(argv[2], "trap", 4) == 0 ? argv[2][4] - '0' : 0;
  const int fault = argc == 3 && strncmp(argv[2], "fault", 5) == 0 ? argv[2][5] - '0' : 0;
  if (failure == 3) emu::weights(memory.data(), sizeof(Tile));
  emu::run_grid(dim3(failure ? 1 : cases), dim3(threads), 0, [&] {
    if (failure) trap(memory.data(), failure);
    else evaluate(memory.data(), out.data(), fault);
  });
#endif
  auto* file = std::fopen(argv[1], "wb");
  if (!file) return 5;
  const auto count = std::fwrite(out.data(), sizeof(Tile), out.size(), file);
  const int status = std::fclose(file);
  return count == out.size() && status == 0 ? 0 : 6;
}
