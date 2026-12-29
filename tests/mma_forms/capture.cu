// SPDX-License-Identifier: Apache-2.0
// Manual capture on a GB10, without the emulator: the instructions of forms.py on the operands of cases.h. README.md has the commands.
//   capture LINES OUT     LINES has "name selector first count seed", as check.cpp reads them, with a count in eights.
//                         OUT gets the registers of D of all lanes, cases and lines, in that order from the inside
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "cases.h"
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 1210
#error this capture needs a GB10: -gencode arch=compute_121a,code=sm_121a
#endif

struct Out {
  uint32_t d[8];
};
template <class T, int N>
static __device__ __forceinline__ void take(T (&to)[N], const uint32_t* from) {
  for (int i = 0; i < N; i++) to[i] = reinterpret_cast<const T*>(from)[i];
}
typedef void (*Launch)(uint32_t blocks, const cases::Lane* in, Out* out);
#define KERNEL(N)                                                                                            \
  template <int I> __global__ void kernel_##N(const cases::Lane* all, Out* out_all);                         \
  static void launch_##N(uint32_t blocks, const cases::Lane* in, Out* out) { kernel_##N<0><<<blocks, 256>>>(in, out); } \
  template <int I> __global__ void kernel_##N(const cases::Lane* all, Out* out_all)
#define REGISTERS(D, ND, A, NA, NB, C, NC)                                       \
  const uint32_t lane = blockIdx.x * blockDim.x + threadIdx.x;                   \
  const cases::Lane& in = all[lane];                                             \
  D d[ND];                                                                       \
  A a[NA], b[NB];                                                                \
  C c[NC];                                                                       \
  take(a, in.a), take(b, in.b), take(c, in.c);
#define RESULT for (unsigned i = 0; i < sizeof d / sizeof d[0]; i++) memcpy(out_all[lane].d + i * (sizeof d[0] / 4), &d[i], sizeof d[0]);
#include "kernels.inc"

static void ok(cudaError_t e) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
    std::exit(1);
  }
}

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  cudaDeviceProp p{};
  ok(cudaGetDeviceProperties(&p, 0));
  if (!std::strstr(p.name, "GB10") || p.major != 12 || p.minor != 1) return 4;
  FILE *lines = std::fopen(argv[1], "r"), *file = std::fopen(argv[2], "wb");
  if (!lines || !file) return 5;
  constexpr uint32_t kMost = 1024;
  cases::Lane* in;
  Out* out;
  ok(cudaMallocHost(&in, 32 * kMost * sizeof *in));
  ok(cudaMallocHost(&out, 32 * kMost * sizeof *out));
  char name[256];
  unsigned selector, first, count, done = 0;
  unsigned long long seed;
  while (std::fscanf(lines, "%255s %u %u %u %llu", name, &selector, &first, &count, &seed) == 5) {
    const Entry* e = nullptr;
    for (const Entry& x : kEntries) if (!std::strcmp(x.name, name) && x.selector == selector) e = &x;
    if (!e || !count || count > kMost || count % 8) return std::fprintf(stderr, "%s %u %u\n", name, selector, count), 6;
    const emu::mma::Form f = emu::mma::form(name);
    for (uint32_t c = 0; c < count; c++) cases::make(name, f, selector, first + c, seed, in + 32 * c);
    e->launch(count / 8, in, out);
    ok(cudaGetLastError());
    ok(cudaDeviceSynchronize());
    for (uint32_t l = 0; l < 32 * count; l++) std::fwrite(out[l].d, 4, size_t(f.d_words()), file);
    done++;
  }
  if (!std::feof(lines) || std::fclose(file)) return 7;
  std::printf("%s, compute capability %d.%d, %u lines\n", p.name, p.major, p.minor, done);
}
