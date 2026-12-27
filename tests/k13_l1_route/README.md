# The draft head's screen (L1), called by K13

`check.py` calls Sparkplug's `spk_k_head_screen` (`k13_head.cu`) with the drafter's tag, `SPK_M2_HEAD_DRAFT`. K13 passes
the call to the real `spk_m2_draft_head_screen` (`l1_draft_screen.cu`), which launches `k_q2_screen<2>`, `k_q2_select`,
`k_rescore_u4` and `k_pick`. It needs a Sparkplug checkout with the pinned files and is run by hand.

```sh
nice -n 15 python3 -IB tests/k13_l1_route/check.py SPARKPLUG_ROOT [--falsify]
```

The driver, the five cases, the expected bytes and their frozen digests are those of `tests/l1_route`. New here: K13 makes
the call, and the core supplies `short2`, `__shfl_down_sync`, `__syncthreads_or` and `__dsub_rn`. The check takes each
switch away once and requires the compiler to miss that name, at the known lines. The fixture still supplies
`__noinline__`, and `spk_launch` for six `<<<...>>>` in a temporary copy.

`--falsify` adds the four broken copies of `tests/l1_route` and a `k13_head.cu` that ignores the tag.

**Exit 4 is the expected result.** Everything is as predicted, and K13 still does not link without `spk_linear_launch`
(K03). So that the draft calls can run, `head.cpp` has a `spk_linear_launch` that ends the process with exit 5.

## Refused, with no result

| Call | Stops at |
| --- | --- |
| full head | `spk_linear_launch` |
| draft with a confidence | `expf` |
| sampled draft | the launch of `k_pick_draw` |
| head that takes `k_rescore_mma` | that launch |

A tagged call without `x` has to come back with L1's message, an untagged one with K13's.

## What this does not show

- **No call with a result runs `__shfl_down_sync`.** It is compiled and linked. Only the confidence uses it, on sums of
  `expf`. NVIDIA documents up to 2 ULP for CUDA's `expf`, and the C library's need not give the same bits. In the refused
  call, threads that have no candidate skip `expf` and can get to the shuffle before the process stops; that shows nothing.
  `tests/shfl_down_sync` tests the primitive alone. `__syncthreads_or` and `__dsub_rn` are not run with a result either.
- Rounding: all numbers are small integers, so every intermediate value is exact.
- The rest of what `tests/l1_route` lists: other row counts, non-finite exact logits, dependent launches, races between grids.
- No GPU ran. This is no device parity and no coverage of a Sparkplug test.
