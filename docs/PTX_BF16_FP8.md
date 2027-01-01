# Packed BF16 to E4M3 and E5M2 FP8

Inline BF16x2-source conversions to the two FP8 pair formats support
round-to-nearest-even, finite saturation, and optional ReLU on
sm_121a. Each BF16 lane retains its position. The raw BF16 encodings
are left-aligned to the exact FP32 representation before the existing
narrowing rules. ReLU clears sign-marked results, including negative
zero. NaNs map to the positive canonical FP8 NaN.

Spark A gate 1280 independently verifies every BF16 encoding per lane,
including all NaN payloads, signed zero, infinities and midpoint ties.
Swapping E4M3 lanes affects 51,562 rows. Removing E5M2 ReLU affects
49,024 rows. The tested RZ and missing-saturation forms are refused.

[NVIDIA PTX conversion rules](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
