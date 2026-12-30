# Decode native unscaled S2F6 tensor operands to BF16

An S2F6 lane represents a signed byte in units of 1/64. Each of the 256 values fits exactly in BF16. The decoder preserves packed lane order. ReLU clamps negatives to zero. Finite saturation has no numerical effect over this finite range.

This scope is unscaled. The explicit two-scale variants and the
opposite direction are outside this patch.

Decode packed signed fixed-point tensor operands into BF16x2. The exact numerical range makes finite saturation redundant, and ReLU clears negative lanes. GB10 gate 1297 and a binary64 oracle agree on all 262,144 words per panel. Swapping lanes changes 65,280 rows and dropping ReLU changes 49,152 rows. Tested RZ and FTZ forms are refused.

[NVIDIA PTX conversion rules](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt)
