# Inline UE8M0 scale conversion

The inline translator supports UE8M0x2 encoding from an FP32
pair or a BF16x2 register, with RZ or RP and optional finite
saturation, plus BF16x2 widening. The first FP32 operand forms
the high byte. BF16x2 conversions preserve low/high lane order.

The encoder uses the magnitude. RZ selects the lower scale and
RP selects the higher scale when between powers of two. Values
at or below 2^-127 use code zero. Saturation clamps infinity to
code 254. NaNs retain code 255. Widening maps code zero to BF16
2^-127 and code 255 to canonical BF16 NaN, 0x7fff.

GB10 gate 1270 sweeps all BF16 encodings in each lane, all
65,536 packed scale pairs and a stratified FP32 boundary corpus.
Default and unoptimized ptxas produced equal panels. A planted
RP-to-RZ change affects 64,424 rows. Swapping the widening lanes
affects 65,280 rows. Both native and strict lowering reject the
tested RM and FTZ spellings.

[NVIDIA PTX conversion rules](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
