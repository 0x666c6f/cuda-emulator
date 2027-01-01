// SPDX-License-Identifier: Apache-2.0
// What a kernel may not do with launches and memory. stops N runs case N, and prints "done" where it is allowed.
#include <stdio.h>
#include <stdlib.h>
#include "cuda_builtins.h"
#include "device_launch.h"

int main(int argc, char** argv) {
  const int which = argc == 2 ? atoi(argv[1]) : 99;
  alignas(128) static unsigned char region[8192];
  emu::shared_region(region, sizeof region);
  unsigned char* p;
  cudaMalloc(&p, 256);
  if (which == 1) emu::device_launch(1, 1, 0, 0, [] {});
  emu::run_grid(1, 32, 0, [&] {
    if (threadIdx.x) return;
    switch (which) {
      case 0: cudaMemsetAsync(p, 0, 256, 0), emu::device_launch(1, 1, 4096, 0, [] {}); break;
      case 2: cudaMemsetAsync(p, 1, 256, 0); break;
      case 3: cudaMemset2DAsync(p, 16, 1, 8, 4, 0); break;
      case 4: cudaMemcpyAsync(p, p + 128, 16, cudaMemcpyDeviceToDevice, (cudaStream_t)0x7777); break;
      case 5: emu::device_launch(1, 1, 8192, 0, [] {}); break;
      case 6: emu::run_grid(1, 1, 0, [] {}); break;
      case 7: emu::device_launch(1, 1, 0, 0, [] { emu::no_instruction(); }); break;
    }
  });
  puts("done");
}
