# The draft head's screen (L1) on the tensor core path

`tests/l1_route` and `tests/k13_l1_route` refuse a head that takes `k_rescore_mma`: one whose columns are not a multiple of
512. Here it runs. `check.py` calls `spk_m2_draft_head_screen` (`l1_draft_screen.cu`), and Sparkplug's own launcher runs
`k_q2_screen`, `k_q2_select`, `k_rescore_mma` and `k_pick`. It needs a Sparkplug checkout with the nine files that
`tests/l1_route` pins, for example `daa208b9`, and is run by hand:

```sh
nice -n 15 python3 -IB tests/l1_mma_route/check.py SPARKPLUG_ROOT [--falsify]
```

The fixture supplies `__noinline__`, and `spk_launch` for six `<<<...>>>` in a temporary copy (`tests/l1_route`). Everything
else that the route needs is behind switches of the core or the adapter.

| Case | Head | Activation rows | Cap | Candidates |
| --- | --- | --- | --- | --- |
| four rows | 1024 x 576 | 4 | 64 | 20, 31, 8, 38 |
| one row | 1024 x 576 | 1 | 64 | 34 |
| more candidates than blocks | 256 x 192 | 2 | 200 | 162, 159, for 128 blocks a row |
| an infinite scale | 48 x 192 | 3 | 64 | 48 each; one logit is infinite in each row, once positive |

The first two have the head shape, rows, cap and shortlist of `four_rows_on_the_tensor_core_path` and
`one_row_on_the_tensor_core_path` in Sparkplug's `tests/m2_l1.rs`. Their tensors and margin are the fixture's.

## Only numbers that nothing rounds

An `mma` may add in an order of its own, and the last bits of a logit can depend on it. So activations, codes, zero points
and scales are small multiples of powers of two. `check.py` works out every logit in integers, from the definition and not
in the kernel's groups, ranges or order, and refuses a candidate whose products add up to `2^24` units or more. Below that
every number on the way is an FP32 number, in any order, fused or not.

Each case runs with two fills of the output memory, three seeds (the order of warps and lanes) and the block orders
`ascending`, `descending` and `seeded:7`. Compared are all bytes of the approximate logits and block maxima, candidate ids,
exact logits, picks and the control block, 512 guard bytes on both sides of each, and the log of launches with grid, threads
and shared bytes. The inputs must not change. Inputs and expected bytes have frozen digests.

`--falsify` adds eight broken copies, six of them of `k_rescore_mma`, and requires the first wrong field in each case.
It also builds two changes that these cases **cannot see**: the activations in all eight columns of the `mma` instead of one,
and an update that rounds three times instead of twice.

## Refused, with no result

A head on the 4-bit integer path (`k_rescore_u4`, see `tests/l1_route`), a draft with a confidence (`expf`), and a sampled
draft (`k_pick_draw`). `check.py` has no expected bytes for sums of `2^24` units or more.

## What this does not show

- Rounding, of the `mma` or of the update after it. So not that these are the bits of the device's full head, which
  `m2_l1.rs` asks for, nor that `k_linear_decode` gives them; that kernel does not run here.
- Random or real tensors, rows without a number, heads of 192 tiles or more (fewer column ranges), K13's screen, which
  shares `k_rescore_mma` and can give it a control block for faults.
- Races between grids, dependent launches, replay from a CUDA graph.
- No GPU ran. This is no device parity and no coverage of a Sparkplug test.
