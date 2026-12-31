# Dual-scale S2F6 widening to packed BF16

Each source byte is a signed fixed-point number in units of 1/64.
Multiply by its corresponding UE8M0 scale before nearest-even
rounding to BF16. Scale byte 255 returns 0x7fff ahead of ReLU.
ReLU clamps negative lanes to positive zero. Finite saturation
maps overflow to the signed largest finite BF16 value. A negative
nonzero input can underflow to negative zero without ReLU.

The panel visits all 65,536 scale/code combinations independently
in each lane. The independent binary64 oracle multiplies exact
dyadics and selects the BF16 result on its normal or subnormal
grid. Swapping the scales and removing ReLU isolate two faults.
CTest target: `inline_ptx_s2f6_expand_scale`.

[PTX conversion specification](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
