# Unscaled packed FP4 and FP6 widening to FP16

The translator supports `cvt.rn{.relu}.f16x2` for E2M1x2,
E2M3x2 and E3M2x2. The plain E2M1 form predates this change.
The first FP16 lane occupies the low 16 bits. FP4 inputs pack
two nibbles in a byte. FP6 inputs place one lane in each byte
and ignore the two high padding bits in each lane.

Each compact finite value is exactly representable in FP16.
Nonzero compact subnormals become normal FP16 values. Plain
widening preserves negative zero, while ReLU clears every
negative lane to positive zero.

Spark A gate 1255 captured all 65,536 register words per FP6
form, consisting of 4,096 distinct payload pairs and all 16
padding combinations. The common counter covers 256 distinct
byte inputs per FP4 form. A swapped E2M3 lane changes 64,512 rows
and removing E3M2 ReLU changes 49,152 rows, each in its own
column. Both ptxas and strict lowering reject the tested
toward-zero and finite-saturation spellings.

[NVIDIA PTX conversion rules](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt) ·
[Capture source](../tests/ptx_fp46_half/expand.cu) ·
[Per-form digests](../tests/ptx_fp46_half/gb10.json)
