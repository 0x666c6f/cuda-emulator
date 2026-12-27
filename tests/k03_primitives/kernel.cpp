// One unchanged kernel file of the K03 slice as a source file of its own; slice.py defines SOURCE and REGION.
#define SPK_L2HINT_K03 0 // plain weight loads, as hosttest's k03_emu.cpp has them
#define SPARKPLUG_EMU_INT_AS_FLOAT
#define SPARKPLUG_EMU_TRAP
#include "cuda_emu.h" // adapters/sparkplug
#include "launch_ex.h"

namespace { // what the kernels' `extern __shared__` arrays name
constexpr size_t kRegion = 128u << 10;
#ifdef BATCH
alignas(128) thread_local unsigned long long smem8[kRegion / 8u];
#define SMEM smem8
#elif defined(FP8)
alignas(128) thread_local uint8_t smem[kRegion];
#define SMEM smem
#else
alignas(128) thread_local uint32_t smem[kRegion / 4u];
#define SMEM smem
#endif
} // namespace

void REGION() { emu::shared_region(SMEM, kRegion); }

#include SOURCE
