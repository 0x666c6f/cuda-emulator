// SPDX-License-Identifier: Apache-2.0
/* The shared memory of a launch for kernels that name it as `extern __shared__ T s[];`. The flags of tools/shared_memory.py make each such name this memory, and
 * cuda_emu_names_launch_memory the function below, which is how a launch knows. Each host thread has its own, as it runs one block at a time. */
#define CUDA_EMU_NO_KERNEL
#include "cuda_emu.h"

extern "C" {
extern thread_local unsigned char cuda_emu_launch_memory[];
alignas(128) thread_local unsigned char cuda_emu_launch_memory[101376 + 4096];  // the most that a block of the device may have, and the guard behind it

void* cuda_emu_launch_memory_here(size_t* bytes) {
  *bytes = sizeof(cuda_emu_launch_memory);
  return cuda_emu_launch_memory;
}
}
