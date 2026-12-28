/* shared_races.h — a check for data races in the launch's shared memory. docs/CUDA_SCOPE.md has the rules.
 *
 * Link cuda_emulator::races in place of cuda_emulator::cuda_emulator. CMake then compiles the target's files with
 * -fsanitize=thread, and the library has the functions the compiler calls at every load and store. No kernel source changes.
 * A program that does not link it has no part of the check. Outside API 1. */
#ifndef CUDA_EMULATOR_SHARED_RACES_H
#define CUDA_EMULATOR_SHARED_RACES_H

#include <stdint.h>

namespace emu {
/* Loads, stores, atomics and cp.async accesses in dynamic and static shared memory checked in the last launch. */
uint64_t shared_accesses_checked();
}  // namespace emu

#endif
