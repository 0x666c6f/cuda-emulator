# FP32 to TF32 on GB10

The inline translator supports ten [TF32 conversion][ptx] spellings.
Nearest-even and toward-zero support optional finite saturation and
ReLU. Ties-away supports optional finite saturation. The destination
is a 32-bit register storing the sign, exponent and ten fraction bits
in the high bits.

The normal path rounds the FP32 magnitude at bit 13. ReLU clears
negative finite results, negative infinity and negative zero. Finite
saturation clamps a rounded infinity to the largest finite TF32
magnitude with the input sign. Rounding and classification operate on
integer bits, independent of host floating-point settings.

For FP32 NaN inputs, GB10 with NVCC 13.5.79 returned `0x7fffe000`
under nearest-even and toward-zero, including their saturation and
ReLU variants. Under ties-away it preserved the sign and truncated
payload, including payloads that truncate to infinity. The saturated
ties-away variant subtracted one TF32 quantum from that truncated
magnitude. These NaN bits describe the measured GB10 target and compiler build.

The [fixture](../tests/ptx_tf32_narrow/narrow.cu) sweeps all 8,192
discarded-bit patterns in 16 neighborhoods and adds 131,072 deterministic
pseudorandom FP32 words. GB10 outputs are stored independently for all
ten forms. Native builds at default and zero ptxas optimization agree.
Changing only the plain ties-away opcode to nearest-even changes only its
column, which must then equal the existing nearest-even column. Strict
translation and ptxas both reject the tested downward-rounding and
ties-away-plus-ReLU variants.

Run `ctest --test-dir build -R '^inline_ptx_tf32_narrow$' --output-on-failure`
to compare complete panels and the [per-form digests](../tests/ptx_tf32_narrow/gb10.json).
Native captures use `nvcc -std=c++17 -O3 -arch=sm_121a` with the fixture
source, optionally adding `-Xptxas=-O0` or `-DMUTANT`. The output is
`pairs.bin`.

[ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt
