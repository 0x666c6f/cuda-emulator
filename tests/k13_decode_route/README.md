# The full head through K13 and K03's FP16 path

`tests/k13_k03_route` runs heads of 512, 1024 and 1536 columns, which K03 gives to `k_linear_u4`. A head whose columns are a
multiple of 32 but not of 512 goes to `k_linear_decode<W_INT4>`, which that fixture refuses. Here it runs. `check.py` calls
`spk_k_head_screen` (`k13_head.cu`) twice on one head: all rows of activations, then `SPK_ROWS_COMMIT` for the last one. Both
calls go through Sparkplug's own `spk_linear_launch` to `k_linear_decode`, then to `k_head_post`.

It needs a Sparkplug repository with commit `daa208b9` and is run by hand:

```sh
nice -n 15 python3 -IB tests/k13_decode_route/check.py SPARKPLUG_GIT_REPOSITORY [--falsify | --keep FOLDER]
```

`k03_linear.cu`, `k03_batch.cu`, `k04_fp8.cu` and `k13_head.cu` compile unchanged, from an archive with pinned digests.

## Only numbers that nothing rounds

`k_linear_decode` adds `s * (c - z * sx)` for each group of 32 columns, with `c` from two FP16 `mma`. The source does not say
whether the compiler fuses those operations, and the PTX manual leaves open in which order and with which rounding an `mma`
adds. The last bits of a logit can depend on both. So the fixture's launcher first reads the head and the activations and
computes, for each logit,

    S = sum over all columns of |s| (code + z) |x|        u = the lowest bit that a product s x can have

Every number on the way, in any order, fused or not, is a multiple of `u` and at most `S`. If `S < 2^24 u`, all of them are
FP32 numbers: nothing is rounded, and the logit is the matrix product itself. Otherwise the launch is refused. So is an
activation or scale that is not finite, not a normal number, or (activations) not exact in FP16.

`check.py` computes the logits in integers from the codes, zero points, scales and activations, without K03's groups, ranges
or order. It computes `S / u` too, apart from the launcher.

## What is compared

| Case | Head | Rows | Column ranges |
| --- | --- | --- | --- |
| one row, a block of three tiles | 48 x 416 | 1 | 8, uneven |
| eight rows | 80 x 1056 | 8 | 8, one of five groups |
| four column ranges | 3088 x 352 | 3 | 4, uneven |
| two column ranges | 6160 x 160 | 2 | 2, uneven |
| one column range | 12304 x 96 | 5 | 1 |
| four ranges for want of memory | 16 x 26304 | 1 | 4, uneven: eight do not fit in 98304 bytes |
| four rows in two launches | 32 x 8800 | 3 + 1 | 8, uneven |
| one group | 64 x 32 | 6 | 1 |
| no argmax | 128 x 736 | 7 | 8, uneven |
| the largest sums | 16 x 64 | 1 | 2, `S = 2^24 - 1` units |

Each runs with two fills of the output memory, three seeds (the order of warps and lanes) and the block orders `ascending`,
`descending` and `seeded:7`. Compared are the logits, the shortlisted argmax, the step control, 512 guard bytes on both sides
of each, and the log of launches: name, grid, threads, shared bytes and the warps that ran an `mma`. The inputs must not change.

## Refused, with no result

| Call | Stops at |
| --- | --- |
| sums of `2^24` units or more; numbers not finite, not normal, not exact in FP16 | the launch of `k_linear_decode` |
| MXFP8 head | the launch of `k_linear_decode<W_MXFP8>` |
| BF16 head | `k_linear_decode_bf16` |
| 512 columns, 1, 3 and 5 rows | `k_linear_u4`, `k_linear_u4_rows`, `k_linear_u4_batch` |
| 9 rows, or 5 rows that one launch cannot hold | `k_linear_fp16_batch` |
| K13's own screen, a draft of L1 | the fixture's refusals in place of `spk_head_q2_screen` and `spk_m2_draft_head_screen` |
| 424 columns, a head of 40 rows | K03's own `SPK_E_INVALID` |

## Controls (`--falsify`)

- Three copies compute the same numbers by another way and must not change a byte: both products fused, an `mma` that adds in
  integers (`emu/mma_exact.h`), and the column ranges added backwards.
- With the refusal compiled out and activations that need rounding, the fused copy has to give other logits than the source.
- Nine broken copies have to be wrong in the predicted cases, and first in the predicted field.
- A K03 in which each block also clears its successor's outputs is right in `ascending` order and wrong in the other two.
- Without the barrier before the ranges are added, three seeds have to give three different results.
- The program does not link without any of K03's or K04's files, or without the two refusals.

## Run, and only linked

| File | Runs in a call with a result | Only linked |
| --- | --- | --- |
| `k13_head.cu` | `spk_k_head_screen`, `k_head_post` | |
| `k03_linear.cu` | `spk_linear_launch`, INT4 `launch_tiles`, `k_linear_decode<W_INT4>` | all other launchers and kernels |
| `k03_batch.cu` | `spk_linear_batch_takes`, a question on the CPU; its answer is no | `spk_linear_batch`, all kernels |
| `k04_fp8.cu` | nothing | everything |

## What the fixture supplies

- `spk_launch` with the list of kernels, the log (`tests/k13_k03_route/launches.h`), the check of the inputs and the
  shared-memory regions; a count of the `mma`.
- The two refusals above. They return nothing: a call that gets there ends the process.
- The switches of the merged wrappers `tests/k03_primitives/kernel.cpp` and `tests/k13_l1_route/head.cpp`, among them no L2
  hints (`SPK_L2HINT_K03 0`).

## What this does not show

- Any rounding of K03. By construction no accepted input can tell fused from separate operations, one order of sums from
  another, or one `mma` from another. Activations and scales of eight random bits are refused, so expect the same of a real
  model's.
- Other epilogues, K03's own entry point, launches inside a fork, timing, and races between blocks or grids.
- No GPU ran. The heads are synthetic. This is no device parity and no coverage of a Sparkplug test.
