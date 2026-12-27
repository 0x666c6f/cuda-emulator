/* Opt-in byte race detection for dynamic shared memory and explicitly registered global memory.
 * Link sparkplug::cuda_emulator_races in place of sparkplug::cuda_emulator. Outside API 1. */
#ifndef SPARKPLUG_CUDA_EMULATOR_SHARED_RACES_H
#define SPARKPLUG_CUDA_EMULATOR_SHARED_RACES_H

#include <stddef.h>
#include <stdint.h>

namespace emu {
/* Existing metric: instrumented loads, stores and atomics in shared memory checked in the last launch. */
uint64_t shared_accesses_checked();
/* Every intercepted nonempty access to a registered global range in the last launch (not its byte count). */
uint64_t global_accesses_checked();
/* Explicitly designate disjoint, live host buffers as device global memory. The registrations are local to the
 * launching host thread and persist until cleared. Make/clear them outside kernels. Each run_grid resets access
 * history, but shared-memory barriers and serial host block execution do not order different CTAs' global accesses. */
void register_global_memory(const void* base, size_t size);
void clear_global_memory();
}  // namespace emu

#endif
