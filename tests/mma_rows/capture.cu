// SPDX-License-Identifier: Apache-2.0
// Manual capture on a GB10, without the emulator: the instructions of forms.py on cases.h. README.md has the commands.
//   capture OUT [SEED]     OUT gets the registers and the shared memory after each instruction and case
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "cases.h"
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1210
#error this capture needs a GB10: -gencode arch=compute_121a,code=sm_121a
#endif

#define KERNEL(N, INSTRUCTION)                                                                                      \
  template <int I>                                                                                                  \
  __global__ void kernel_##N(const cases::Case* all, cases::Result* results) {                                      \
    __shared__ __align__(16) unsigned char shared[cases::kBytes];                                                   \
    const cases::Case& in = all[blockIdx.x];                                                                        \
    cases::Result& out = results[blockIdx.x];                                                                       \
    for (unsigned i = threadIdx.x; i < sizeof shared / 4; i += 32) ((uint32_t*)shared)[i] = ((const uint32_t*)in.shared)[i]; \
    __syncwarp();                                                                                                   \
    void* p = shared + in.offset[threadIdx.x];                                                                      \
    (void)p;                                                                                                        \
    uint32_t r[4];                                                                                                  \
    for (int i = 0; i < 4; i++) r[i] = in.r[threadIdx.x][i];                                                        \
    INSTRUCTION;                                                                                                    \
    __syncwarp();                                                                                                   \
    for (int i = 0; i < 4; i++) out.r[threadIdx.x][i] = r[i];                                                       \
    for (unsigned i = threadIdx.x; i < sizeof shared / 4; i += 32) ((uint32_t*)out.shared)[i] = ((uint32_t*)shared)[i]; \
  }                                                                                                                 \
  static void launch_##N(const cases::Case* in, cases::Result* out) { kernel_##N<0><<<cases::kCases, 32>>>(in, out); }
#include "kernels.inc"

static void ok(cudaError_t e) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
    std::exit(1);
  }
}

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  cudaDeviceProp p{};
  ok(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  FILE* file = std::fopen(argv[1], "wb");
  if (!file) return 5;
  cases::Case* in;
  cases::Result* out;
  ok(cudaMallocHost(&in, cases::kCases * sizeof *in));
  ok(cudaMallocHost(&out, cases::kCases * sizeof *out));
  for (const Entry& e : kEntries) {
    for (uint32_t i = 0; i < cases::kCases; i++) cases::make(emu::mma::rows(e.name), i, argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 0, in[i]);
    e.launch(in, out);
    ok(cudaGetLastError());
    ok(cudaDeviceSynchronize());
    std::fwrite(out, sizeof *out, cases::kCases, file);
  }
  if (std::fclose(file)) return 7;
  std::printf("%s, compute capability %d.%d, %zu instructions\n", p.name, p.major, p.minor, sizeof kEntries / sizeof kEntries[0]);
}
