# Dual-scale FP8 expansion to packed BF16

Both E4M3 and E5M2 pairs convert to BF16 with nearest-even rounding.
Each compact byte uses the matching byte in the UE8M0 scale register,
representing 2 to the power of scale minus 127. NaN in either operand
maps to 0x7fff. ReLU clamps negatives and negative zero to positive
zero. Finite saturation clamps infinity or overflow to the signed
largest finite BF16 value. The ordinary forms preserve signed zero.

The panel visits every combination of scale and FP8 code in each lane.
The independent oracle multiplies exactly in binary64, then rounds to
the BF16 grid. The native mutations swap the scale bytes and remove
finite saturation from E5M2. Native default and assembler O0 give the
same result. Run CTest `inline_ptx_fp8_dual_scale`.

See the [PTX conversion specification](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt).
