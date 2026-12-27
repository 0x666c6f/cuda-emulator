/* shared_races.h — a check for data races in the launch's shared memory. docs/CUDA_SCOPE.md has the rules.
 *
 * Link sparkplug::cuda_emulator_races in place of sparkplug::cuda_emulator. CMake then compiles the target's files with
 * -fsanitize=thread, and the library has the functions the compiler calls at every load and store. No kernel source changes.
 * A program that does not link it has no part of the check. Outside API 1. */
#ifndef SPARKPLUG_CUDA_EMULATOR_SHARED_RACES_H
#define SPARKPLUG_CUDA_EMULATOR_SHARED_RACES_H

#include <stdint.h>

namespace emu {
/* Loads, stores and atomics in shared memory that were checked in the last launch of this host thread. */
uint64_t shared_accesses_checked();
}  // namespace emu

#endif
