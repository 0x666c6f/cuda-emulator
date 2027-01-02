# FP32 to packed FP16 and BF16 with RN modifiers

Inline `cvt.rn` supports ReLU, finite saturation and their combination
for `f16x2.f32` and `bf16x2.f32`. The two existing plain RN forms
serve as reference columns. The first FP32 operand supplies the high
halfword. Rounding is nearest-even including at subnormal boundaries.

NaN results use 0x7fff. ReLU clears a negative lane including negative
zero. Finite saturation clamps infinity and finite overflow that would
round to infinity to the largest finite value of the appropriate sign.

GB10 gate 1279 covers exact lifts of every destination encoding, the
midpoint of each finite interval, and its immediate FP32 neighbors.
The corpus is exhaustive over these boundaries, not all FP32 pairs.
Removing FP16 saturation changes 24 rows. Removing BF16 ReLU changes
196,096 rows. Tested RP and PZO forms are refused.

[NVIDIA PTX conversion rules](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
