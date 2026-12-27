# K04's prefill on the inputs of its own tests

Manual CPU check of Sparkplug's `spk_k_linear_prefill` at commit `daa208b9142bcdd594e85aae89a371ba24d63e94`. The unchanged
launcher and `k_linear_gemm` run on the emulator, with the shapes, weights and activations of three tests in Sparkplug's
`tests/prefill.rs`:

| Test | Shapes (N x K, rows) | Epilogues |
| --- | --- | --- |
| `row_counts_around_a_batch_and_a_block` | INT4 384 x 96 and MXFP8 16 x 224, 9 to 145 rows | `f32`, `bf16`; INT4 also `wht64` |
| `every_format_and_epilogue_meets_the_reference_at_the_edges_of_the_blocking` | INT4, MXFP8 and BF16 1,088 x 608, 205 rows | `f32`, `bf16`, `add`, `half`, `wht64`. **Not `relu2`** |
| `a_model_shape` | INT4 3,072 x 1,536 and MXFP8 768 x 3,072, 100 rows | `f32` and `wht64` |

From the repository root, on Linux with GNU C++17 and Python 3.9 or later:

```sh
python3 -IB tests/k04_ordinary/check.py SPARKPLUG_ROOT
```

It takes about half a minute on 8 threads. Exit 0 means that every line below holds.

- **Oracle**: `oracle.cpp`, one value after the other, without kernel or emulator code. It makes the inputs, quantizes the
  weights and predicts every byte of the output. `check.py` has the SHA-256 of all calls, answers and faults, and compiles no
  kernel if the oracle gives others. `check.py --freeze` stops after that.
- **Bound of the Sparkplug test**: the oracle also has the sums in the order of the reference backend. No row of an answer is
  further from them than the test allows: 1e-5 for `f32`, 2e-3 for the others.
- **57 calls, 2 or 4 runs each**: different block, warp and lane orders and two memory fills. Output, inputs and at least
  2,048 guard bytes around each buffer must have the predicted bytes, and the launch the predicted grid.
- **11 faults**, each one edit in a private copy of the kernel file, in 29 calls with two runs each. Grid and memory are
  predicted for each. Three of the calls are just below the size at which the fault shows, and stay right.

The pinned Sparkplug files, the build flags and the probe are those of [k04_slabs](../k04_slabs/README.md). `check.py` edits a
private copy of the probe so that it takes any format and epilogue.

## What the runs assume

- **`mma` rounds the exact sum once** (`emu/mma_exact.h`). PTX does not say how a device rounds it. The answers are the exact
  bytes under this rule only, so a device may give others within the test's bound.
- **The lanes of a warp meet once per group of 32 columns.** For INT4 and MXFP8 a lane reads scales that other lanes have
  just put into the warp's scratch, and the source has no `__syncwarp` between the two. The probe adds the meeting, as in
  `k04_slabs`. A control without it gets both formats wrong. So their results hold only if a warp runs that stretch in step,
  and this check does not show that a device does. BF16 has no scales. It is right with and without the meeting.

## Limits

- **The three `relu2` calls are not covered.** They use approximate PTX instructions that the emulator does not have. The
  check expects each to stop without output, so the second test above is covered in part only.
- The inputs and quantizers are written again from the Rust source. The Rust tests themselves did not run.
- More than one slab is in `k04_slabs`. An output off an 8-byte boundary, NaN, infinities and the FP8 path are not here.
- Launches and blocks run one after the other. This says nothing about device memory order, speed or occupancy.
- No device parity and no production coverage. The fixture is not in the runner's list or in CI.
