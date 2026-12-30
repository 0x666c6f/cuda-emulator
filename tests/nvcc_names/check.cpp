// kernel.cu on the CPU, compiled with `-include nvcc.h`.
#include "kernel.cu"

#include "words.h"

// The kernel has no memory of the launch. The scheduler wants a region all the same, to see that nothing is written behind it.
alignas(128) thread_local int shared[1024];

int main() {
  static unsigned long long in[kWords], out[kSlots * kThreads];
  int sum = 0;
  inputs(in);
  emu::shared_region(shared, sizeof shared);
  emu::run_grid(kBlocks, kBlock, 0, [&] { unchanged(in, out, &sum); });
  return written(out, sum);
}
