#ifndef CUDA_EMULATOR_PTX_TRAPS_H
#define CUDA_EMULATOR_PTX_TRAPS_H

#include "cuda_emu.h"

/* PTX that is not here: `asm(…)` and `asm volatile(…)`, in the files included after this one, stop the
 * process where they run. The second stays one statement: an empty asm whose operand does it. */
#define asm(...) emu::no_instruction()
#define volatile(...) ("" : : "r"((emu::no_instruction(), 0)))

#endif
