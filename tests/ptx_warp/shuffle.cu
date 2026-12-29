// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif

using U = uint32_t;
struct Inputs { U a, b, c; };
struct Results { U data[4], valid[4]; };
constexpr U rows = 32 * 32 * 32 * 32;
constexpr U stride = 128 * 32;
static_assert(sizeof(Inputs) == 12 && sizeof(Results) == 32);

__global__ void sweep(const Inputs* src, Results* dst) {
  const U block = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
  for (U i = block * blockDim.x + threadIdx.x; i < rows; i += stride) {
    Inputs v = src[i];
    Results& out = dst[i];
#define SH(J, MODE) \
    asm volatile("{ .reg .pred p; shfl.sync." MODE ".b32 %0|p, %2, %3, %4, 0xffffffff;" \
                 " selp.u32 %1, 1, 0, p; }" : "=r"(out.data[J]), "=r"(out.valid[J]) \
                 : "r"(v.a), "r"(v.b), "r"(v.c))
    SH(0, "idx");
    SH(1, "up");
    SH(2, "down");
    SH(3, "bfly");
#undef SH
  }
}

#include "capture.h"

int main() {
  std::vector<Inputs> src(rows);
  std::vector<Results> dst(rows);
  U seed = 0x42131a3fu;
  for (U i = 0; i < rows; ++i) {
    seed = seed * 1664525u + 1013904223u;
    const U lane = i & 31u, b = i >> 5 & 31u;
    const U c = (i >> 10 & 31u) | (i >> 15 << 8);
    // Data retains an unambiguous source lane even if high words repeat.
    src[i] = {(seed & ~31u) | lane, b | ((seed << 3) & ~31u), c | ((seed >> 3) & ~0x1f1fu)};
  }
  save("shuffle.in", src);
  run(src, dst);
  save("shuffle.out", dst);
}
