// SPDX-License-Identifier: Apache-2.0
// The answers of the GPU, with the cuda/warp of the toolkit. Nothing of the emulator is in this file.
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#include <vector>
#include "cases.h"

static void ok(cudaError_t e) {
  if (e != cudaSuccess) fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)), exit(3);
}
template <class Case> void run(const char* name) {
  const size_t n = size_t(Case::count) * 32;
  std::vector<u64> out(n);
  u64* d;
  ok(cudaMalloc(&d, n * 8)), ok(cudaMemset(d, 0x11, n * 8));
  kernel<Case><<<kBlocks, 64>>>(d);
  ok(cudaGetLastError());
  ok(cudaMemcpy(out.data(), d, n * 8, cudaMemcpyDeviceToHost)), ok(cudaFree(d));
  printf("%s %zu\n", name, n), fwrite(out.data(), 8, n, stdout);
}
// One case to a file of its own, with -DPART=k for k from 0 to 7, so that nvcc can work on them side by side. PART 0 has main.
#ifndef PART
#error "build with -DPART=0 to -DPART=7 and link the eight"
#endif
template <int K, class Case> void part(const char* name) {
  if constexpr (K % 8 == PART) run<Case>(name);
}
#define DECLARE(k) void part_##k(int which);
DECLARE(0) DECLARE(1) DECLARE(2) DECLARE(3) DECLARE(4) DECLARE(5) DECLARE(6) DECLARE(7)
#define NAME_(k) part_##k
#define NAME(k) NAME_(k)
enum { kFirst = __COUNTER__ + 1 };
void NAME(PART)(int which) {
#define RUN(name, ...) { constexpr int k = __COUNTER__ - kFirst; if (which == k) part<k, __VA_ARGS__>(#name); }
  CASES(RUN)
}
#if PART == 0
int main() {
  void (*const parts[8])(int) = {part_0, part_1, part_2, part_3, part_4, part_5, part_6, part_7};
  for (int k = 0; k < 64; ++k) parts[k % 8](k);
}
#endif
