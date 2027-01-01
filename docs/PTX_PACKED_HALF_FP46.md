# Narrow packed FP16 and BF16 to FP4 and FP6

The inline translator supports `cvt.rn.satfinite{.relu}` from FP16x2
or BF16x2 to E2M1x2, E2M3x2 or E3M2x2. Each lane narrows directly
from its source encoding with round-to-nearest-even. FP4 output
places the low lane in the low nibble. FP6 reserves the top two
bits of each output byte and leaves them clear.

Finite overflow and infinity saturate to the finite endpoint of the
same sign. NaNs of either sign map to the positive finite endpoint.
Without ReLU, negative zero and negative values that round to zero
retain the sign. ReLU clears the sign-marked lane to positive zero.

The capture gives each lane every encoding of the relevant 16-bit
source format. One lane is an odd affine permutation of the other,
so the capture is exhaustive per lane. It samples the joint space of
operand pairs. CUDA 13.5.79 default and unoptimized ptxas produced
identical reference panels on GB10. Reversing the FP16-to-E2M3 lanes
changes 55,072 rows. Removing BF16-to-E3M2 ReLU changes 49,024 rows.
Neither mutation changes another column. The native assembler and
strict lowering reject the tested RZ and missing-saturation forms.

[NVIDIA PTX conversion rules](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt) ·
[Capture source](../tests/ptx_packed_half_fp46/pack.cu) ·
[Per-form digests](../tests/ptx_packed_half_fp46/gb10.json)
