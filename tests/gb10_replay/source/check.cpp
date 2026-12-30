// kernel.cu on the CPU, compiled with `-include nvcc.h`.
#include "kernel.cu"

#include "words.h"

alignas(128) thread_local int shared[1024];

int main() {
  alignas(256) static unsigned long long in[4 * kThreads], out[2 * kCases * kThreads], cells[kThreads];
  memset(out, 0xEE, sizeof out);  // so that a result nobody writes shows
  inputs(in);
  emu::weights(in, sizeof in);
  emu::shared_region(shared, sizeof shared);
#define RUN(k) emu::run_grid(kBlocks, kBlock, 0, [&] { part##k(in, out, cells); });
  RUN(0) RUN(1) RUN(2) RUN(3) RUN(4) RUN(5) RUN(6) RUN(7)
  const auto region = [] { emu::shared_region(shared, sizeof shared); };
  emu::blocks_together(4, region);
  emu::run_grid(dim3(2, 2, 2), dim3(kBlock), dim3(2, 1, 2), 0, [&] { clusters(in, out, 0, kThreads); });
  emu::run_grid(dim3(8), dim3(kBlock), dim3(0, 0, 0), 0, [&] { clusters(in, out, kHalf, kThreads); });
  return answers(in, out) ? 0 : 1;
}
