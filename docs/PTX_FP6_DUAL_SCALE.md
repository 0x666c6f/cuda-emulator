# Dual-scale FP6 expansion to packed BF16

Pairs of E2M3 or E3M2 values widen to BF16 with a separate UE8M0 scale
in each lane. The scale represents (2^{s-127}) for bytes 0–254.
Byte 255 produces the BF16 NaN even with ReLU. ReLU clamps negatives
and negative zero to +0. Finite saturation clamps overflow to the
signed largest finite BF16 encoding. The ordinary forms preserve
signed zero. FP6 has no source NaNs or infinities. Each FP6 byte
requires zero in its two high padding bits.

The panel visits every legal FP6-code and scale-byte combination
independently in each lane. Native default and assembler O0 agree
with an independent binary64 dyadic oracle. The seeded mutations
swap scale bytes and drop saturation. The strict replay rejects
invalid instruction modifiers and nonzero FP6 padding. Replay with
CTest `inline_ptx_fp6_dual_scale`.

See the [PTX conversion specification](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt).
