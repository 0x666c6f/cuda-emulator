# FP64 narrowing to FP16 and BF16 registers

The scalar floating-point `cvt` forms lower inline PTX with a double source
and a 16-bit destination register. FP16 and BF16 support `rn`, `rz`, `rm`
and `rp`. The four FP16 forms also have a `.sat` variant that clamps to
[0, 1], maps NaNs to +0 and normalizes -0 to +0. The ordinary forms keep
the sign on underflow and on NaNs, retain the leading NaN payload bits,
and set the quiet bit. FP64 finite inputs round directly to the short
encoding with no FP32 intermediate.

The fixture sweeps every signed destination encoding. It also checks the
binary64 values immediately below, at and above each finite short-format
midpoint, plus binary64 extrema, signed zeros, smallest subnormals, and
signaling and quiet NaNs. The independent Python oracle finds adjacent
finite values in a table of exact powers-of-two sums. It rounds between
them by comparing to their midpoint or selecting an endpoint. This
covers directed overflow, underflow, the FP16 saturation interval and
differences that would disappear after an FP32 intermediate.

Run `ctest -R '^inline_ptx_f64_short_round$' --output-on-failure` after
building the emulator. NVCC 13.5 compilation targeted
`-gencode arch=compute_121a,code=sm_121a` with both default and `-Xptxas=-O0`
assembler optimization. The in-tree golden stores a digest for each
instruction column and for the whole panel. Valid mutations replace
FP16 nearest-even with toward-zero and remove FP16 unit saturation
from the toward-positive form. The strict translator and native
assembler reject the invalid FP64-to-FP16 flush qualifier and
FP64-to-BF16 unit saturation. See [PTX ISA cvt](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt).
