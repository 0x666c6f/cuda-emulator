// The emulator of main: g++ -include cuda_builtins.h. check: one block after the other. check together: blocks side by side.
#include "kernel.cu"

#include "records.h"

alignas(128) thread_local unsigned char dynamic_bytes[48000 + 4096];

int main(int n, char**) {
  static unsigned long long offsets[OBJECTS * COLUMNS * kMost], bases[OBJECTS * 8];
  const auto region = [] { emu::shared_region(dynamic_bytes, sizeof dynamic_bytes); };
  region();
  if (n > 1) emu::blocks_together(4, region);
  int number = 0;
  for (const Launch& l : kLaunches) {
    memset(offsets, 0xEE, sizeof offsets), memset(bases, 0xEE, sizeof bases);
    emu::run_grid(l.blocks, l.block, l.bytes, [&] { l.variables ? with_variables(offsets, bases, l.bytes) : without_variables(offsets, bases, l.bytes); });
    if (!record(number++, l, offsets, bases)) return 1;
  }
  return fflush(stdout) != 0;
}
