# FP32 pairs narrowed to FP8 on GB10

The inline translator adds `cvt.rn.satfinite.e5m2x2.f32` and the
`cvt.rn.satfinite.relu.{e4m3x2,e5m2x2}.f32` forms. The existing
plain E4M3 conversion is the positive control. See the [PTX conversion specification][ptx].

The first source contributes the upper byte. Each source is rounded
directly from its FP32 bits to the FP8 nearest-even grid. Overflow and
infinities saturate to the largest destination magnitude. NaNs
canonicalize to `0x7f`. ReLU clears any remaining negative sign-bit
lane including negative zero. Without ReLU, negative zero is preserved.

The [fixture](../tests/ptx_fp32_fp8/narrow.cu) tests all exact FP32 lifts of
the binary16 encodings and their adjacent FP32 words for nonzero finite
values. It also tests deterministic pseudorandom FP32 words. Each lane
visits the full corpus in a different order. The extra FP32 bits around
the boundaries discriminate the required direct rounding from premature
rounding to binary16.

Spark A device capture uses CUDA 13.5.79 with
`nvcc -std=c++17 -O3 -arch=sm_121a`. The unmodified ptxas and ptxas O0
builds have the same complete panels. A separate `-DMUTANT` build removes
ReLU only from E5M2. That column must become identical to plain E5M2, and
all other columns must be unchanged. Native assembly and strict CPU
translation refuse the tested toward-zero forms and the forms missing
required finite saturation.

Replay the [per-form digests](../tests/ptx_fp32_fp8/gb10.json) with
`ctest --test-dir build -R '^inline_ptx_fp32_fp8$' --output-on-failure`.

[ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt
