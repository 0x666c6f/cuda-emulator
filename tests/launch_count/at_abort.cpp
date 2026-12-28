// SPDX-License-Identifier: Apache-2.0
// Test executables only. Observe the calling thread's count before abort, outside a signal handler.
#include "cuda_emu.h"

extern "C" [[noreturn]] void __real_abort();
extern "C" [[noreturn]] void __wrap_abort() {
  printf("launches=%llu\n", (unsigned long long)emu::launch_count());
  fflush(stdout);
  __real_abort();
}
