# Scalar FP32 to FP16/BF16 with ReLU and finite saturation

All 12 forms use round-to-nearest-even or round-toward-zero. ReLU maps
negative non-NaN values, including negative zero, to positive zero.
Finite saturation clamps both signs of infinity and rounding overflow.
All tested NaNs produce the canonical word `0x7fff`.

The 65,536 inputs include both signs, subnormals, FP16 transition points,
BF16 midpoints, infinities, NaNs, and a deterministic bit-pattern sweep.
The checker compares each column's SHA-256 digest with CUDA 13.5.1 GB10
captures. Removing FP16 ReLU and replacing BF16 finite saturation with
ReLU each changes only the intended column. The binary64 lattice oracle
can independently regenerate the capture digests with `freeze.py`.
