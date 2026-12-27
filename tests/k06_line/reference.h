#pragma once
#include <stddef.h>
#include <stdint.h>

// What a result rests on beyond the text of the kernel.
struct Open {
  uint64_t tanh = 0;   // calls of tanhf that neither saturate nor get a value of zero or less
  uint64_t order = 0;  // tensor instructions whose result could depend on the order of their additions
  uint64_t fused = 0;  // `sum += scale * value` that a compiler fusing the two would change
  uint64_t norm = 0;   // values of `out` that fusing `sq += v * v` would change
};

// h: FP16 [4096], y: FP32 [768] of one route. `a` is finite or NaN.
void reference(const uint8_t* record, const uint16_t* a, uint64_t mask, float clamp, float weight, uint16_t* h, float* y, Open* open);
// out: BF16 [768] of one token, from its slots' y [top_k, 768], zero where a slot has no route.
void reference_norm(const float* y, uint32_t top_k, const uint16_t* weight, float eps, uint16_t* out, Open* open);
