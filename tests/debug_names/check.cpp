// SPDX-License-Identifier: Apache-2.0
// debug_names KIND EVENT WHO   64 threads each leave a mark, thread WHO, or all for -1, makes the call, and each leaves a second mark. Prints the marks.
// KIND: none, trap, brkpt or event
#define CUDA_EMU_TRAP
#define CUDA_EMU_DEBUG_NAMES
#include "cuda_runtime.h"
#include "launch_ex.h"
#include "cuda_builtins.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

static_assert(std::is_same_v<decltype(&__brkpt), void (*)()> && std::is_same_v<decltype(&__prof_trigger), void (*)(int)>);

alignas(128) static unsigned char region[8192];  // a launch wants a guard behind its shared memory, also when it uses none
static unsigned marks[128];

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  const bool trap = !std::strcmp(argv[1], "trap"), breakpoint = !std::strcmp(argv[1], "brkpt"), event = !std::strcmp(argv[1], "event");
  const int number = std::atoi(argv[2]), who = std::atoi(argv[3]);
  emu::shared_region(region, sizeof region);
  emu::run_grid(1, 64, 0, [&] {
    const unsigned i = threadIdx.x;
    marks[i] = 1000u + i;
    if (who < 0 || int(i) == who) {
      if (trap) __trap();
      if (breakpoint) __brkpt();
      if (event) __prof_trigger(number);
    }
    marks[64 + i] = 2000u + i;
  });
  int first = 0, second = 0;
  for (unsigned i = 0; i < 64; ++i) first += marks[i] == 1000u + i, second += marks[64 + i] == 2000u + i;
  std::printf("%d %d\n", first, second);
}
