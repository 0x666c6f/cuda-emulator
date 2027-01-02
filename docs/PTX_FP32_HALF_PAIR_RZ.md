# FP32 to packed FP16 and BF16 with RZ

The translator supports `cvt.rz{.relu}{.satfinite}` from a pair
of FP32 operands to FP16x2 or BF16x2 on sm_121a. The first
operand produces the high halfword. Finite values truncate
toward zero, including results in the subnormal range. Finite
overflow clamps to the largest finite value. Infinity stays
infinite unless saturation is requested. NaNs produce 0x7fff
before the optional ReLU rule clears a negative lane to zero.

Spark A gate 1272 uses exact lifts of all 65,536 destination
encodings per lane, neighboring FP32 words at finite nonzero
boundaries and deterministic random FP32 words. The reference
and mutant panels each contain 262,144 operand pairs per form.
Removing FP16 saturation changes the rows containing infinity.
Removing BF16 ReLU changes the negative lanes, including
negative zero. The tested RP and PZO spellings are rejected.

[NVIDIA PTX conversion rules](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
