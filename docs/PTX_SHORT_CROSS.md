# Scalar FP16 and BF16 interchange in inline PTX

The eight scalar `cvt` forms take a 16-bit source register and write a
16-bit destination register. Both directions support nearest-even,
toward zero, toward minus infinity and toward plus infinity. NaNs
map to 0x7fff. Signed zeros and infinities retain their sign.
Finite values round directly to the destination using integer
significands, with directed overflow and gradual underflow.

The GB10 fixture visits every 16-bit word in each direction and checks
one digest per instruction plus the complete output panel. Independent
binary64 lattice search gives the expected result without sharing the
integer rounding engine. Both native assembler optimization settings
agree. Mutations switch FP16-to-BF16 nearest-even and BF16-to-FP16
toward-plus-infinity to toward-zero. Run CTest `inline_ptx_short_cross`.

See the [PTX conversion specification](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt).
