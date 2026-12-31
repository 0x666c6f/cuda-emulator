# Scalar FP16 and BF16 widening to FP64

`cvt.f64.f16` and `cvt.f64.bf16` widen every finite value exactly.
The GB10 results preserve signed zero and infinity. NaNs retain their
sign and source payload in the high bits of the double significand,
and the conversion sets the quiet bit. `cvt.sat.f64.f16` clamps to
[0, 1], maps NaNs to +0 and normalizes -0 to +0.

The fixture sweeps every 16-bit input for each form. The independent
oracle decodes exact dyadic values into host binary64 and checks
NaN bits separately. The valid controls remove saturation and
strip the widened BF16 NaN payload while retaining the quiet bit.
The invalid forms try the unsupported flush and saturation modifiers
on BF16-to-FP64. Replay with CTest `inline_ptx_short_f64`.

See the [PTX conversion specification](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvt).
