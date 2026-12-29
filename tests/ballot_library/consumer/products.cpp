// SPDX-License-Identifier: Apache-2.0
#include "products.h"

#include "cuda_builtins.h"
#include "mma_gb10.h"

void NAME(SIDE, _fp16)(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) { emu::mma_fp16(c, a, b); }
void NAME(SIDE, _bf16)(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) { emu::mma_gb10::bf16(c, a, b); }
