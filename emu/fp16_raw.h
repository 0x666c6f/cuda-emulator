// SPDX-License-Identifier: Apache-2.0
// The words of FP16 and BF16 numbers and pairs without arithmetic, as cuda_fp16.h and cuda_bf16.h of the toolkit have them.
#ifndef CUDA_EMU_FP16_RAW_H
#define CUDA_EMU_FP16_RAW_H

#include <stdint.h>

struct alignas(2) __half_raw { uint16_t x; };
struct alignas(4) __half2_raw { uint16_t x, y; };
struct alignas(2) __nv_bfloat16_raw { uint16_t x; };
struct alignas(4) __nv_bfloat162_raw { uint16_t x, y; };

#endif
