# K03's FP16 batch kernels: more launch plans, one oracle

Manual CPU check of Sparkplug's `spk_k_linear_decode` at commit `daa208b9142bcdd594e85aae89a371ba24d63e94`, for the rows that
go to `k_linear_fp16_batch` and then to `k_linear_parts`. The rule under test: a row has the same bits whatever the number of
rows beside it and however the launch plan cuts the matrix into blocks, warps, rounds and windows of staged activations. The
unchanged launchers and kernels run on the emulator. Every input is synthetic.

[tests/k03_primitives](../k03_primitives) already runs both kernels: 9 rows of a 128 x 256 matrix, compared with the same rows
alone, in one block order. This check adds the other plans and an answer that comes from no kernel.

From the repository root, on Linux with GNU C++17 and Python 3.9 or later:

```sh
python3 -IB tests/k03_batch_rows/check.py SPARKPLUG_ROOT
```

It takes less than a minute. Seven Sparkplug files are checked by SHA-256 and copied to a temporary directory before anything is
compiled. Exit 0 means that every line below holds.

| Case, N x K | What it adds |
| --- | --- |
| MXFP8 32 x 8192, 5 rows | 8 rows or fewer that one launch of `k_linear_decode` cannot stage |
| MXFP8 64 x 736, 17 rows | 24-row kernel, ranges of 2 and 3 groups, `ADD_BF16` |
| MXFP8 64 x 3072, 32 rows | 32-row kernel, 48 groups a block in two windows, two ranges, the 64-point rotation |
| MXFP8 1168 x 256, 10 rows | 37 blocks, one round |
| the same call, first behind a fork | 36 blocks at most: 19 blocks, two rounds, the same bits; `room` goes from 1 to 2 |
| INT4 16 x 8224, 5 rows | the 8-row kernel, 257 groups in two blocks |
| INT4 128 x 512, 10 rows | the rotation, which keeps INT4 off the integer path |
| INT4 64 x 736, 24 rows | 24-row kernel on the side lane: that lane's buffer, and the last launch by `spk_launch_alone` |
| INT4 16 x 288, 25 rows | 32-row kernel, FP16 output |

- **Launches**: kernel, grid, threads and shared memory of both launches are predicted, and no other launch may happen.
- **Oracle**: a sequential Python program, written before the first build. It predicts every byte of memory: the sums of every
  column range, outputs, inputs, the other lane's buffer, and guard bytes around each buffer, room for one more row at least.
- **Rounding**: scales from 2^-12 to 2 make the running sums round, so the order of groups and ranges counts.
- **6 runs a case**: ascending, descending and `seeded:17` blocks, two memory fills, six warp and lane orders. The probe reports
  the orders it saw, and they must differ.
- **138 rows alone**, by `k_linear_decode`: the bits they have in the batch.
- **36 calls refused before a launch**, with the published status and message and no byte written. An unknown block order and
  a source with one more byte are refused too.
- **13 faults**, each one edit in a private copy of `k03_batch.cu`. Each must be found in exactly the predicted cases, in three
  runs. For the order of the ranges the oracle says which cases those are.

## Limits

- Every group's sum of 32 products is exact in binary32 here. So the answer does not depend on how a tensor core rounds, nor on
  the fused operations that `tests/k03_decode_ffma` is about. Sums that round inside an `mma` are not covered.
- Rows that a batch does not have are zeroed in shared memory. Nothing shows it if they are not, as their sums are dropped.
- `CLAMPED_RELU2_BF16`, NaN, infinities, E4M3 codes above 120 and the integer kernel `k_linear_u4_batch` are not covered.
- `red` in `k_linear_parts` is static shared memory, which the emulator does not poison between blocks.
- Launches and blocks run one after the other. This says nothing about two calls that overlap, device memory order, speed or
  occupancy.
- No device parity and no production coverage. The fixture is not in the runner's list or in CI.
