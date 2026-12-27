# K03 commit-row selection with exact synthetic INT4 data

Run from the emulator root with a local Sparkplug checkout containing the files pinned in
`pins.json`. Python checks the input files before building two private CPU executables.

```sh
python3 -IB tests/k03_commit_row/check.py /path/to/sparkplug
```

This checks the selection in `linear::the_commit_row_selects_the_activation_and_output_row`
(`tests/linear.rs:146`). It uses the same dimensions, three activation rows, commits 0 and 2,
INT4G32_T16 weights and FP32 stores. It uses synthetic data and does not execute Rust, the
ReferenceBackend or CUDA. No device accuracy or coverage follows from this check.

## What runs

The original `spk_k_linear_decode` calls `spk_linear_launch`, `launch_tiles`, `launch_u4`
and `k_linear_u4`. Its `first_row` result selects both the input offset at line 235 and
the store at line 334 of `k03_linear.cu`. The test observes exactly one launch of 86 blocks
of 768 threads with 34,560 bytes of dynamic shared memory. The last block has one live tile.
The test supplies the launch wrapper and the test-only integer MMA implementation from
`tests/k03_int_mma` for line 168 only (unsigned 4-bit by signed 4-bit, zero accumulator).
Other inline assembly and unexpected routes stop. L2 hints are disabled.

The reference forms each dense logical row before packing into tiles. It accumulates
`sum((code - zero) * numerator)` with Python integers and scales once by a power of two.
BF16 activations are exact multiples of 1/64. Each dot magnitude in integer units is at most
3072 × 15 × 127 = 5,852,160, below 2²⁴. Scaling the integer result into FP32 is exact.
Rows and slots are compared as bytes, including both unused output rows and guards.
The input weights, activations, addend and control must survive unchanged.

## Boundary and controls

For each output channel the scale and zero point are repeated across all 96 groups.
The warp may replace a shared line before another lane finishes reading it. Repeating
the words makes their values invariant under that replacement in this emulator. No
barrier is added. This **does not resolve** ordering for general weights. The test
rejects a changed scale or zero-point line before launching.

* For each commit the runner checks seed 1 with ascending blocks and seed 2 with descending blocks.
* Negative controls independently force input row zero or output row zero on commit 2.
  Each must match its predicted wrong full buffer in a separate invocation of the fault binary.
* A missing control must trigger the consumer's invalid-argument check before launch.
  The probe refuses row 3 and both metadata changes. Disabling the test MMA binding
  must reach the emulator's unsupported-instruction trap.
