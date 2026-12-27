// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

// What a result rests on beyond the text of the kernel.
struct Terms {
  uint64_t tanh = 0;   // calls of tanhf that neither saturate nor get a value of zero or less
  uint64_t order = 0;  // tensor instructions whose result could depend on the order of their additions
};

// h: FP16 [4096], y: FP32 [768] of one route. `a` is finite or NaN.
void ring_reference(const uint8_t* record, const uint16_t* a, uint64_t mask, float clamp, float weight, uint16_t* h, float* y, Terms* terms);
