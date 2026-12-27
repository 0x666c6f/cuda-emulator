/* __syncwarp() has no operands. The build has UBSan's nonnull-attribute check, which stops where a null pointer goes to
 * memcpy, even for 0 bytes. */
#include "api.h"
#include "cuda_builtins.h"

namespace {
alignas(128) uint8_t region[4096]; /* the guard only: the kernel has no shared memory */
}

int main() {
  emu::require_build();
  emu::shared_region(region, sizeof region);
  for (uint64_t seed = 1; seed <= 16; ++seed) {
    uint32_t words[2][64] = {}, wrong = 0;
    emu::B.rng = seed;
    emu::run_grid(2, 64, 0, [&] {
      const uint32_t t = threadIdx.x;
      uint32_t* row = words[blockIdx.x];
      for (uint32_t round = 1; round <= 3; ++round) {
        row[t] = 100 * round + t;
        __syncwarp();
        for (uint32_t i = t & ~31u; i < (t | 31u) + 1; ++i) wrong += row[i] != 100 * round + i;
        __syncwarp();
      }
    });
    if (wrong) {
      fprintf(stderr, "seed %u: %u reads came before another lane's write\n", unsigned(seed), wrong);
      return 1;
    }
  }
}
