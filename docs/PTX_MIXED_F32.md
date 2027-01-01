# Mixed-precision add, sub and fma (inline PTX)

PTX ISA 8.6 has `add`, `sub` and `fma` with half operands and an FP32 result. `ptxas` 13.5 takes 56 spellings for `sm_121a`:

| Form | Operands | Spellings |
|---|---|---|
| `add{.rnd}{.sat}.f32.{f16,bf16} d, a, c` | `a` half, `c` FP32 | 20 |
| `sub{.rnd}{.sat}.f32.{f16,bf16} d, a, c` | `d = a - c` | 20 |
| `fma.rnd{.sat}.f32.{f16,bf16} d, a, b, c` | `a`, `b` half, `c` FP32 | 16 |

`.rnd` is `.rn`, `.rz`, `.rm` or `.rp`; `fma` needs one. `ptxas` refuses `mul` of this kind, `.ftz`, `.rna`, `.satfinite`
and `.relu` here, and so does the emulator (`emu/ptx_mixed.h`).

What a GB10 does (gpuq job 2269, 62,390,272 words in [tests/ptx_mixed_f32](../tests/ptx_mixed_f32/README.md)):

- The half operands widen to FP32 without loss; then the sum, or the fused product and sum, rounds once to FP32 in the mode.
  A product of two halves fits in FP32, so `fma` is one rounding of the exact `a * b + c`.
- No flush: subnormal halves and subnormal FP32 results stay (51,931 subnormal results in the capture).
- Every NaN result is `0x7fffffff`, whatever the payloads and signs of the operands, also for `sub`. An infinity times zero,
  and infinities of opposite signs, give it too.
- `.sat` gives +0 for NaN, for -0 and for everything below; 1.0 for everything from 1.0 up.
- An exact zero sum is +0, -0 in `.rm`, and -0 when both terms are -0; overflow follows the mode (largest finite in `.rz`,
  and toward zero in `.rm` and `.rp`).

Forms without a rounding mode are `.rn`. As for `add.f32` (docs/PTX_DEFAULT_ROUNDING.md), `ptxas` may fuse such a form, so the
translator takes them only with `--fmad-off`. In a test, `ptxas` kept `mul.f16` and `add.f32.f16` apart (`HMUL2`, `FHADD`),
in one statement and in two.
