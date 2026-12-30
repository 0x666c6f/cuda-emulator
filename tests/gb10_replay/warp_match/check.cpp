// The emulator of main: g++ -DCUDA_EMU_ENABLE_MATCH_SYNC -DCUDA_EMU_LONGLONG_AS_DOUBLE -include cuda_builtins.h. check INPUT > answers
#include "kernel.cu"

#include "records.h"

alignas(128) thread_local int shared[1024];

int main(int, char** args) {
  static word_t words[kThreads];
  static unsigned masks[kThreads], out[kColumns * kThreads];
  if (!input(args[1], words, masks)) return 1;
  memset(out, 0xEE, sizeof out);
  emu::shared_region(shared, sizeof shared);
  emu::run_grid(kBlocks, kBlock, 0, [&] { match(words, masks, out); });
  return answers(out) ? 0 : 1;
}
