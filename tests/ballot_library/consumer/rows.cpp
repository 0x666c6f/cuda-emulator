// SPDX-License-Identifier: Apache-2.0
#include "rows.h"

#include "cuda_builtins.h"

void NAME(SIDE, _rows)(uint32_t (&r)[4], const volatile uint32_t* row) { emu::ldmatrix_x4(r, const_cast<const uint32_t*>(row)); }
void NAME(SIDE, _store)(volatile uint32_t* to, uint32_t value) { *to = value; }
