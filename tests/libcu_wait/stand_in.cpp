// SPDX-License-Identifier: Apache-2.0
// The header in front of libcu++, without a libcu++: check.py puts a stand-in behind it, whose two functions are those of the real one. stand_in.cpp HOW PUBLISH: 0 waits with the yield, 1 with the sleep.
#include <cuda/std/__thread/threading_support.h>
#include "cuda_builtins.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

alignas(128) static unsigned char region[64 + 4096];
int main(int argc, char** argv) {
  if (argc != 3) return 9;
  const int how = atoi(argv[1]), publish = atoi(argv[2]);
  const auto rest = [=] { how ? stand_in::sleep_for(20000) : stand_in::yield(); };
  rest();  // on the host: the system's
  emu::shared_region(region, sizeof region);
  unsigned words[2][96] = {}, waited = 0;
  emu::run_grid(2, 96, 64, [&] {
    volatile unsigned* const flag = (volatile unsigned*)region;
    const unsigned t = threadIdx.x;
    if (t == 0) flag[0] = 0, flag[1] = 0;
    __syncthreads();
    if (t == 95) {
      flag[1] = 77 + blockIdx.x;
      if (publish) flag[0] = 1;
    }
    while (!flag[0]) ++waited, rest();
    words[blockIdx.x][t] = flag[1] + t;
  });
  for (unsigned b = 0; b < 2; ++b)
    for (unsigned t = 0; t < 96; ++t)
      if (words[b][t] != 77 + b + t) return 1;
  if (!waited) return 2;
  rest();
  puts("exact");
}
