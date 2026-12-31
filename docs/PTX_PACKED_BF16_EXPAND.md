# Unscaled packed FP4, FP6 and FP8 widening to BF16

The translator supports `cvt.rn{.relu}{.satfinite}.bf16x2` from
`e2m1x2`, `e2m3x2`, `e3m2x2`, `e4m3x2` and `e5m2x2` on
`sm_121a`. The output lane order follows the input. FP4 uses
a byte with two nibbles. FP6 and FP8 use two bytes. FP6 ignores the
top two padding bits in each input byte.

Every finite input is exactly representable in BF16. FP8 NaNs widen
to the canonical positive BF16 word `0x7fff`. E5M2 infinity keeps
its sign and either stays infinite or maps to the signed largest
finite BF16 value with `.satfinite`. ReLU clears a negative lane
including negative zero. NaN canonicalization takes precedence.

Each FP6 and FP8 column covers all 65,536 register words. That
is 4,096 distinct FP6 payload pairs, with every combination of
padding bits. Each FP4 column repeats the 256 byte encodings
because the fixture reads the low byte of a common 16-bit counter.
CUDA 13.5.79 default and unoptimized ptxas produced equal panels on
GB10. The planted E2M3 operand reversal and E5M2 omission of
finite saturation changed 64,512 and 1,020 rows in their respective
columns. Strict lowering and ptxas both reject the tested RZ and FTZ
spellings.

[NVIDIA PTX conversion rules](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt) ·
[Capture source](../tests/ptx_packed_bf16_expand/expand.cu) ·
[Per-form digests](../tests/ptx_packed_bf16_expand/gb10.json)
