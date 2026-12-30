# Same-format floating conversions on GB10

The inline translator supports `cvt.f16.f16`, `cvt.bf16.bf16`,
`cvt.sat.f16.f16`, `cvt.ftz.f32.f32`, `cvt.sat.f32.f32`,
`cvt.ftz.sat.f32.f32` and `cvt.sat.f64.f64`. These use no explicit
integer rounding modifier. See the [PTX conversion specification][ptx].

Saturation clamps to the interval from positive zero through one. It
returns positive zero for negative inputs, including negative zero, and
NaNs. FTZ alone preserves the sign of a flushed subnormal. In this GB10
capture the two bare 16-bit conversions and unsaturated FP32 FTZ
canonicalize NaNs to the positive all-ones magnitude of the result type.
The stand-in operates on raw bits without host floating-point arithmetic.

Bare FP32 and FP64 conversions remain refused. At default ptxas
optimization they preserve the input bits in this fixture. At ptxas O0,
FP32 canonicalizes NaNs and FP64 quiets signaling NaNs while preserving
sign and the other payload bits. The two native captures provide a
counterexample to a single translation for these spellings. NVCC and
strict translation also refuse the planted BF16 saturation and FP64 FTZ
variants.

The [fixture](../tests/ptx_fp_self/convert.cu) visits all 65,536 values
of each 16-bit encoding plus 131,072 FP32 and FP64 words per form drawn
from edges, signed subnormal and NaN panels, and pseudorandom words.
Two native builds and a third build with only the FP32 FTZ modifier
removed use independent result columns. Removing FTZ changes only its
column, which then matches native plain FP32 at default optimization.
The CPU replay compares all seven supported columns and checks that
the two optimization-dependent spellings are still refused.

Run `ctest --test-dir build -R '^inline_ptx_fp_self$' --output-on-failure`
to compare [per-form digests](../tests/ptx_fp_self/gb10.json). Native builds
use `nvcc -std=c++17 -O3 -arch=sm_121a` with the fixture, optionally
adding `-Xptxas=-O0` or `-DMUTANT`. They write `pairs.bin`.

[ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt

## Combining with TF32 lowering

Same-format floating conversions use their own opcode registration.
When composing with FP32-to-TF32 and integer conversion support, keep
all three registrations. Replay both FP self-conversion and TF32 tests
on the composed tree to check independent lowering and the separate FTZ
and rounding mutations.
