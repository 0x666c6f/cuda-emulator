// The emulator of main: g++ -DCUDA_EMU_ENABLE_REDUCE_SYNC -include cuda_builtins.h. check INPUT > answers
#include "kernel.cu"

#include "records.h"

alignas(128) thread_local int shared[1024];

int main(int, char** args) {
  static unsigned words[kThreads], masks[kThreads], out[kDeclarations * kThreads];
  if (!input(args[1], words, masks)) return 1;
  memset(out, 0xEE, sizeof out);
  emu::shared_region(shared, sizeof shared);
  emu::run_grid(kBlocks, kBlock, 0, [&] { reduce(words, masks, out); });
  return answers(out) ? 0 : 1;
}
