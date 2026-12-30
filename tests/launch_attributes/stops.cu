// SPDX-License-Identifier: Apache-2.0
// What a GB10 does and the emulator refuses, one for each number
#include <cstdlib>
#include "host.h"

__global__ void plain_barrier(int*) { cg::this_grid().sync(); }

int main(int, char** argv) {
  start();
  void* args[] = {&o};
  cudaLaunchAttribute both[] = {with(2, words(1)), cluster(2)};
  cudaLaunchAttribute large[] = {cluster(2), with(11, words(24, 1, 1))};
  switch (atoi(argv[1])) {
    case 0: cudaLaunchCooperativeKernel(only, 257, 32, args, 0, s); break;
    case 1: ex(both, only, 6, 32, o); break;
    case 2: ex(large, only, 24, 32, o); break;
    case 3: plain_barrier<<<1, 1>>>(o); break;
  }
}
