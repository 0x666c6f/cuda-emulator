// Emulator only: lane 1 asks the four predicates about a variable on lane 0's
// stack. A GB10 answers local for another lane's local variable and no shared
// space (tests/address_lanes, 10,656 words from two GB10 runs).
#include <cstdint>
#include <cstdio>

#include "cuda_builtins.h"
#include "ptx_traps.h"

#define TEST(space, addr, dst) asm volatile("{ .reg .pred p; isspacep." space " p, %1; selp.u32 %0, 1, 0, p; }" : "=r"(dst) : "l"(addr))

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  uint32_t out[4]{};
  alignas(128) static uint8_t shared[4096];
  emu::shared_region(shared, sizeof(shared));
  emu::run_grid(dim3(1), dim3(32), 0, [&] {
    alignas(16) uint8_t local[32]{};
    static const uint8_t* peer = nullptr;
    if (threadIdx.x == 0) peer = local + 8;
    __syncthreads();
    if (threadIdx.x == 1) {
      TEST("local", peer, out[0]);
      TEST("shared", peer, out[1]);
      TEST("shared::cta", peer, out[2]);
      TEST("shared::cluster", peer, out[3]);
    }
    __syncthreads();
  });
  auto* file = std::fopen(argv[1], "wb");
  if (!file) return 5;
  const auto count = std::fwrite(out, 1, sizeof(out), file);
  return std::fclose(file) == 0 && count == sizeof(out) ? 0 : 6;
}
