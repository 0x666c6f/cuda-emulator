// SPDX-License-Identifier: Apache-2.0
// What a lane does that waits in libcu++ for the others: `waits barrier` and the rest have to stop, `waits none` has the calls that need no other lane.
#include "api.h"
#include "cuda_builtins.h"
#include <cuda/barrier>
#include <cuda/latch>
#include <cuda/semaphore>
#include <cuda/std/atomic>

alignas(128) static unsigned char shared[4096];
int main(int argc, char** argv) {
  const auto is = [&](const char* name) { return argc == 2 && !strcmp(argv[1], name); };
  emu::shared_region(shared, sizeof shared);
  cuda::barrier<cuda::thread_scope_block> barrier(32);
  cuda::latch<cuda::thread_scope_block> latch(32);
  cuda::counting_semaphore<cuda::thread_scope_block> semaphore(is("none") ? 32 : 31);
  cuda::std::atomic<int> word(0);
  int through = 0;
  emu::run_grid(1, 32, 0, [&] {
    if (is("barrier")) barrier.arrive_and_wait();
    if (is("latch")) latch.arrive_and_wait();
    if (is("semaphore")) semaphore.acquire();
    if (is("atomic")) word.wait(0);
    if (is("none")) {
      semaphore.acquire();
      latch.count_down();
      __syncthreads();
      latch.wait();
      word.wait(1);
      if (!latch.try_wait()) emu::stop("the latch is not open");
      ++through;
    }
  });
  if (through != 32) return 1;
  puts("32 lanes needed no other one");
}
