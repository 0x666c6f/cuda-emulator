# K03: a window of 2 to 4 rows

Run from the repository root with g++ (C++17), GNU binutils and Python 3.10+ on little-endian Linux:

```sh
python3 -IB tests/k03_window_rows/check.py --freeze        # the predictions alone, no compiler
python3 -IB tests/k03_window_rows/check.py SPARKPLUG_ROOT  # a checkout of Sparkplug at daa208b9
```

Sparkplug's `spk_k_linear_decode` runs with its unchanged `k03_linear.cu` over an INT4 matrix of 3072x1536: windows of
2, 3 and 4 rows, each of their rows alone, and a window whose second row has a NaN (FP32 only). The epilogues are FP32,
BF16, ReLU2, ADD and FP16. The inputs follow the Sparkplug tests `a_window_of_rows_is_bit_for_bit_its_rows_alone` and
`rows_of_a_window_do_not_leak_into_each_other`. `oracle.py` computes every result from the numbers, without the
kernel. The digest of inputs, results, launches and fault results is checked before anything is compiled.

## Results

The four kinds of runs are separate. A `FINDING` line is not a pass, but the script fails if it is not as predicted.

| Run | One row, `k_linear_u4` | Window, `k_linear_u4_rows` |
| --- | --- | --- |
| Ordinary, unchanged | every byte right | **every row wrong** |
| Race check, unchanged | stops: line 308 reads what 296 wrote | stops: lines 508 and 498, or 509 and 493 |
| Ordinary, declared schedule | not run | every byte right, and equal to the rows alone |
| Race check, declared schedule | no race, every byte right | no race, every byte right |

In both kernels the lanes of a warp write a line of scales and zero points to shared memory, and then read each
other's words without a `__syncwarp` in between. In the emulator a lane runs until it has to wait for the others. In
`k_linear_u4` an `mma` comes before the reads, so the one-row results are right. In the window kernel
nothing does, so lanes read words that are not written yet.

The declared schedule is one `__syncwarp()` before those reads, in a private copy of the file. It is a control to show
that the rest of the window kernel computes the right values, not a result of Sparkplug's kernel. It is enough for this
shape only: a column range has four groups here, so a block writes each line once a round.

Five more private copies, all with the declared schedule, have one fault each: scales, digit sums, exponents, digits
of the second pair of rows, and the order of the partial sums. Every wrong value is predicted. Also checked: the bytes
around and in the inputs, the launch, four orders of blocks and lanes for FP32, and the refusal of five rows, a
misaligned output, an unknown order of blocks and a changed source file.

## Limits

- Not a pass of either Sparkplug test. No Rust test runs, and the inputs are transcribed.
- Only this shape and 2 to 4 rows. The first Sparkplug test has six more shapes and windows of up to 8 rows.
- Nothing here says what a GPU does without the `__syncwarp`. No device parity, timing or production coverage.
- The number of wrong values with the unchanged window kernel is printed, not predicted.
- The PTX of `mma` is replaced by `../k03_int_mma/int_mma.h`, and the L2 prefetch by nothing.
