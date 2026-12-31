#ifndef CUDA_EMULATOR_PTX_TRAPS_H
#define CUDA_EMULATOR_PTX_TRAPS_H

#include "cuda_emu.h"

#ifdef CUDA_EMULATOR_TRANSLATE_PTX
#include "ptx_inline.h"
#include "ptx_s2f6_encode.h"
#include "ptx_tensor.h"
#include "ptx_bulk.h"
#include "ptx_tile.h"
#include "ptx_wmma.h"
#include "ptx_surface.h"
#include "ptx_s2f6_decode.h"
#ifdef CUDA_EMU_ENABLE_TEXTURES
#include "ptx_texture.h"
#endif

// Include last, before device code. The marker is deliberately not legal C++
// on its own. Skipping tools/inline_ptx.py must never send PTX to the host ISA.
cuda_emu_ptx_translation_required
#define asm cuda_emu_ptx_asm
#define __asm__ cuda_emu_ptx_asm
#define __asm cuda_emu_ptx_asm
#else
// The original opt-out path stops at use. Include the statement, without
// evaluating any of its operands. The volatile form stays one statement.
#define asm(...) ::emu::stop("an instruction the emulator does not have (" #__VA_ARGS__ ")")
#define __asm__(...) asm(__VA_ARGS__)
#define __asm(...) asm(__VA_ARGS__)
// These are function-like on purpose. A volatile qualifier on a
// variable is not followed by the asm argument list.
#define __volatile(...) volatile(__VA_ARGS__)
#define __volatile__(...) volatile(__VA_ARGS__)
#define volatile(...) ("" : : "r"((::emu::stop("an instruction the emulator does not have (" #__VA_ARGS__ ")"), 0)))
#endif

#endif
