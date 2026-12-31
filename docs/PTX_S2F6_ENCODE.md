# Lower native unscaled S2F6 fixed-point quantization

An S2F6 lane represents a signed byte in units of 1/64. Each FP32 or BF16 lane rounds once with ties to even, clamps to the signed byte range and retains input order. NaNs map to the positive endpoint. ReLU clamps negatives to zero before packing.

This scope is unscaled. The explicit two-scale variants and the
opposite direction are outside this patch.

Encode FP32 pairs and BF16x2 into S2F6x2 with nearest-even rounding, finite saturation and optional ReLU. GB10 gate 1296 and a binary64 oracle agree on 262,144 words per panel. Swapping FP32 lanes changes 45,647 rows. Dropping BF16 ReLU changes 30,003 rows. Tested RZ and missing saturation are refused.

[NVIDIA PTX conversion rules](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
