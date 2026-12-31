# Mixed-precision add, sub and fma from inline PTX

`add`, `sub` and `fma` with FP16 or BF16 operands and an FP32 result, the 56 spellings that `ptxas` 13.5 takes for `sm_121a`
(`FHADD` and `FHFMA` on a GB10). The rule is in [docs/PTX_MIXED_F32.md](../../docs/PTX_MIXED_F32.md).

- `generate.py` writes `mixed.cu` from `mixed.cu.in`. The same source ran on a GB10 (nvcc `-arch=sm_121a`, gpuq job 2269, twice
  with the same results) and runs here through `tools/inline_ptx.py`.
- 17 blocks of 65,536 rows: every 16-bit value of the half operand `a` against 16 chosen pairs (`b` for `fma`, the FP32 `c`):
  signed zeros, subnormals of both widths, the largest finite values, infinities, quiet and signaling NaN with payloads,
  cancellation and the edges of `.sat`; then a block of random `a`, `b` and `c`.
- `gb10.json` holds the SHA-256 of each form in each block and of all 249,561,088 bytes of rows. The check needs all of them.
- `oracle.py` computes every result with integers only, without the emulator, and checks every 61st row (all rows agreed
  with the GB10 when it was written: 62,390,272 words).
- Controls: a build with `add.rz.sat.f32.bf16` and `fma.rm.f32.f16` swapped for their neighbours must change just those two
  forms, and give the GB10 digests of the neighbours; six spellings that `ptxas` refuses stop by name; without
  `--fmad-off` the forms without a rounding mode stop, as `add.f32` does.
