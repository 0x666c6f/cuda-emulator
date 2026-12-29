// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "ptx_traps.h"
#endif

namespace {
using U = uint32_t;
constexpr U width = 128, groups = 64, words = width * groups * 16;
alignas(128) U input[words], output[words];
__device__ U* at(U* addr, U& visits) {
  ++visits;
  return addr;
}

__global__ void direct(const U* x, U* y) {
  extern __shared__ __align__(128) U tile[];
  const U id = width * blockIdx.x + threadIdx.x;
  U* section = tile + 16 * threadIdx.x;
  const U* source = x + 16 * id;
  U hits = 0;
  asm volatile("cp.async.cg.shared.global [%0],[%1],16;"
               :: "r"((uint32_t)__cvta_generic_to_shared(at(section, hits))), "l"(source) : "memory");
  asm volatile("cp.async.ca.shared.global [%0],[%1],8;"
               :: "r"((unsigned)__cvta_generic_to_shared(at(section+4, hits))), "l"(source+4) : "memory");
  asm volatile("cp.async.ca.shared.global [%0],[%1],4;"
               :: "r"((unsigned int)__cvta_generic_to_shared(at(section+6, hits))), "l"(source+6) : "memory");
  asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"
               :: "r"((uint32_t)__cvta_generic_to_shared(at(section+8, hits))), "l"(source+8), "r"(id % 16)
               : "memory");
  asm volatile("cp.async.commit_group;");
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  // Read a neighbor from a different warp. Leave the final four words intact.
  const U* partner = tile + 16 * ((threadIdx.x + 47) % width);
  for (U j = 0; j < 12; ++j) y[16 * id + j] = j == 7 ? hits : partner[j];
}

#ifdef __CUDACC__
void check(cudaError_t v) {
  if (v != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(v));
    std::exit(2);
  }
}
#else
alignas(128) thread_local U tile[width * 16 + 1024];
#endif
}  // namespace

int main(int argc, char**) {
  U seed = 0x69914e5fu;
  for (U i = 0; i < words; ++i) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    input[i] = seed;
    output[i] = 0xcdcdcdcdu;
  }
  constexpr U bytes = width * 16 * sizeof(U);
#ifdef __CUDACC__
  if (argc != 1) return 7;
  cudaDeviceProp p{};
  check(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 8;
  U *x, *y;
  check(cudaMalloc(&x, sizeof(input)));
  check(cudaMalloc(&y, sizeof(output)));
  check(cudaMemcpy(x, input, sizeof(input), cudaMemcpyHostToDevice));
  check(cudaMemcpy(y, output, sizeof(output), cudaMemcpyHostToDevice));
  direct<<<groups, width, bytes>>>(x, y);
  check(cudaGetLastError());
  check(cudaMemcpy(output, y, sizeof(output), cudaMemcpyDeviceToHost));
  check(cudaFree(x));
  check(cudaFree(y));
#else
  emu::shared_region(tile, sizeof(tile));
  // These are integers, not addresses to dereference. The low word of
  // each second address is a valid device address with a different offset.
  for (uint64_t base : {0x100000800ull, 0x1fffffa80ull}) {
    for (U offset = 4096; offset < bytes - 1024; offset += 16) {
      const auto addr = base + offset;
      const U device = U(addr) - 1024;
      if (device >= bytes || device == offset) return 9;
      if (emu::ptx::direct_offset({U(addr),addr},base,bytes,16) != offset) return 10;
    }
  }
  if (argc == 2) {
    // Change only the high word. The old 32-bit test could not see this.
    const auto addr = uintptr_t(tile);
    emu::ptx::direct_offset({U(addr),addr + (uint64_t(1) << 32)},addr,bytes,16);
    return 11;
  }
  emu::run_grid(dim3(groups), dim3(width), bytes, [] { direct(input, output); });
#endif
  for (U id = 0; id < width * groups; ++id) {
    const U lane = id / width * width + (id + 47) % width;
    U want[16];
    std::memset(want, 0xcd, sizeof(want));
    std::memcpy(want, input + 16 * lane, 7 * sizeof(U));
    want[7] = 4;
    std::memset(want + 8, 0, 16);
    std::memcpy(want + 8, input + 16 * lane + 8, lane % 16);
    if (std::memcmp(output + 16 * id, want, sizeof(want))) return 3;
  }
  if (std::fwrite(input, sizeof(input), 1, stdout) != 1 ||
      std::fwrite(output, sizeof(output), 1, stdout) != 1) return 4;
}
