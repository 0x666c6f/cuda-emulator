# FP8 pairs expanded into FP16

The inline translator lowers `cvt.rn.f16x2.e5m2x2` and the
`cvt.rn.relu.f16x2.{e4m3x2,e5m2x2}` forms from the [PTX conversion
specification][ptx]. Plain E4M3 expansion is an existing positive control.

Expansion is exact for finite FP8 values in both formats. The low input
byte feeds the low binary16 word and the high input byte feeds the high
word. Each FP8 decoder canonicalizes its NaNs to FP16 `0x7fff`. ReLU
then independently replaces sign-bit values, including negative zero
and negative infinity, with positive zero. Positive infinity survives.
Neither FP8 decoder requires host floating-point arithmetic.

The [fixture](../tests/ptx_fp8_expand/expand.cu) enumerates all 65,536
packed inputs and stores one independent 32-bit result per form per input.
Spark A ran native code built for `sm_121a` with CUDA 13.5.79. The
default and `-Xptxas=-O0` native panels produced the same digests.
A separate `-DMUTANT` device build swaps input lanes for only the E4M3
ReLU column. The emulator must reproduce that panel bit for bit and
observe a digest change only in that column. The negative control
inserts the unsupported saturation modifier into the E5M2 ReLU form.
Both ptxas and strict CPU translation refuse it.

Run `ctest --test-dir build -R '^inline_ptx_fp8_expand$' --output-on-failure`
to compare complete panels and the four [per-form digests](../tests/ptx_fp8_expand/gb10.json).
To reproduce the native panel, use `nvcc -std=c++17 -O3 -arch=sm_121a`
on the fixture source and run the binary on GB10. The output is
`pairs.bin`, with one row per input in numerical order.

[ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt
