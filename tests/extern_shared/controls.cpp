// SPDX-License-Identifier: Apache-2.0
// What must stop: a race on the memory of the launch, and a store past the end of it. TWICE: a function with two names of it, which the tool must refuse.
#include "cuda_builtins.h"
__global__ void neighbour(int* out, bool sync) {
  extern __shared__ int of_the_launch[];
  of_the_launch[threadIdx.x] = 1;
  if (sync) __syncthreads();
  out[threadIdx.x] = of_the_launch[(threadIdx.x + 1) % 32];
}
__global__ void past(int at) {
  extern __shared__ int of_the_launch[];
  of_the_launch[at] = 5;
}
#ifdef TWICE
__global__ void two_names(int* out, int at) {
  extern __shared__ int one[];
  extern __shared__ int other[];
  one[at] = 1;
  other[at] = 2;
  out[at] = one[at];
}
#endif
int main(int argc, char** argv) {
  const char kind = argc > 1 ? argv[1][0] : 's';
  int out[32];
#ifdef TWICE
  emu::run_grid(1, 32, 128, [&] { two_names(out, threadIdx.x); });
#endif
  emu::run_grid(1, 32, 128, [&] { kind == 'p' ? past(32) : neighbour(out, kind == 's'); });
  return 0;
}
