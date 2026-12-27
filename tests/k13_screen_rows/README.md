# K13 screen and exact rescore, every tile width

[check.py](check.py) runs Sparkplug's head screen on the CPU emulator, from `spk_k_head_screen` (`k13_head.cu`)
through `spk_head_q2_screen` (`k13_screen.cu`) to the INT4 rescore (`head_rescore.cuh`).
[head_zero_ties](../head_zero_ties/README.md) runs the two-row screen; this adds the other widths and shapes.

```sh
nice -n 15 python3 -B tests/k13_screen_rows/check.py "$SPARKPLUG"              # 0: all bytes match, two routes refused
nice -n 15 python3 -B tests/k13_screen_rows/check.py "$SPARKPLUG" --falsify    # 0: all broken copies caught too
nice -n 15 python3 -B tests/k13_screen_rows/check.py "$SPARKPLUG" --link-gate  # 4: open, see below
```

`$SPARKPLUG` is a checkout with the nine source digests in `check.py`; it is only read. CTest does not run this: CI
has no Sparkplug checkout.

## What is the consumer's, and what is not

* `k13_head.cu` and `k13_screen.cu` are compiled as they are. g++ has no `<<<...>>>`, so in a temporary copy of
  `head_rescore.cuh` the two launches that use it become `spk_launch` with the same grid, block, shared bytes and
  argument. Each text must occur exactly once.
* `SPK_L2_HINTS=0`, the consumer's own switch, selects plain `__ldg` loads. The default is inline PTX.
* `atomicAdd`, `atomicAnd`, `atomicOr`, `make_uint4`, the shuffle and `__fsub_rn` are the core's. `short2` and
  `make_short2`, which no core header has, are defined in [screen.cpp](screen.cpp) for this family alone: two
  shorts, aligned to 4 as in CUDA's `vector_types.h`, which `static_assert` holds. A core header can replace them.

## Cases

| Kernel | Cases |
| --- | --- |
| `k_head_screen_rows<8, 12, 16, 24, 32>` | 6, 8, 8, 9, 15, 18, 25, 32 and 32 rows; one and two windows, an odd last group, two rounds, up to 16 entries |
| `k_head_screen<1, 3, 4>` | 1, 3 and 4 rows, two blocks |
| `k_head_collect`, `k_head_order` | after each screen with RESCORE: margin, `min_rank`, ties, a full and an overflowing list, NaN |
| `k_rescore_u4` | the two cases with D a multiple of 512: more candidates than blocks, a NaN logit |
| none | nine shapes that K13 refuses, with status and text |

Each case compares the status, the error text, every launch (kernel, grid, threads, shared bytes), and the
approximate logits, candidates, exact logits and control blocks with 512-byte guards. The driver checks that no
input changed. Two fills and three orders of the warps. `check.py` computes the bytes in plain Python from the
definition of the formats and of the selection; their digests are literals, fixed before the first run. NaNs are
compared as NaN, not by payload.

`--falsify` builds 18 broken copies. For 17 the wrong cases are predicted, with the first wrong word and its value,
or its field where that depends on the data. The last reads past the parameters and has to be stopped.

## Refused

| Route | Stops with |
| --- | --- |
| The audit (FULL), which starts with K03 | `REFUSED: spk_linear_launch (K03) is not linked` |
| `SPK_L2_HINTS=1` | the core's `an instruction the emulator does not have` |

`k_rescore_mma`, the rescore of any other D, is **withheld**: its launch is recorded and compared, but it does not
run, and the exact logits must keep the fill. The emulator's tensor core is not shown to round as the device does.

## The link gate is separate, and open

`--link-gate` builds without the refusals. It exits 4 while only `spk_linear_launch` (`k03_linear.cu`) and
`spk_m2_draft_head_screen` (`l1_draft_screen.cu`) are missing, 0 when K13 links, 1 for anything else. It takes
object files as further arguments.

## Not shown

* The order in which the exact rescore rounds. The data of those cases make every intermediate value exact.
* `k_rescore_mma`, the full head, the audit, the drafter's screen and the L2 hints.
* Blocks run one after the other, so no two blocks race for `flags_out` or a list.
* The model's own head. The weights are synthetic, and no device ran. The cases earn no production coverage.
