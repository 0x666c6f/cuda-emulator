# The full head through K13 and the real K03 launcher

`tests/k13_l1_route` stops where K13 needs `spk_linear_launch`. Here that launcher is Sparkplug's own (`k03_linear.cu`), and
the program links. `check.py` calls `spk_k_head_screen` (`k13_head.cu`) three times on one head and two activation rows:

| Call | Launches |
| --- | --- |
| full head, one row | `k_linear_u4` (K03), `k_head_post` (K13) |
| full head, `SPK_ROWS_COMMIT`, row 1 | the same two |
| tagged `SPK_M2_HEAD_DRAFT`, both rows | `k_q2_screen<2>`, `k_q2_select`, `k_rescore_u4`, `k_pick` (L1) |

It needs a Sparkplug repository with commit `daa208b9` and is run by hand:

```sh
nice -n 15 python3 -IB tests/k13_k03_route/check.py SPARKPLUG_GIT_REPOSITORY [--falsify | --keep FOLDER]
```

## What is compared

Six synthetic heads run with two fills of the output memory, three seeds and the block orders `ascending`, `descending` and
`seeded:7`. Compared are the statuses, logits, shortlisted argmax and step control of K13, all that `tests/l1_route` compares
for L1, 512 guard bytes on both sides of each output, and the log of launches: name, grid, threads, shared bytes and the
warps that ran K03's integer `mma`. The expected bytes come from exact fractions in `check.py`, rounded where K03 rounds;
each logit also has to be within 2^-20 of the FP64 matrix product, relative to the sum of its terms' sizes. Then L1's exact
logits have to be K13's logits of the same rows, bit for bit.

Four of the heads give K03 more than one block. The control for the block order is a K03 in which each block also clears the
first tile its successor writes: right in `ascending` order, wrong in the other two.

## Refused, with no result

A source file may launch only the kernels that `check.py` names for it. Any other launch ends the process before its first
thread, and the message says which kernels ran before.

| Call | Stops at |
| --- | --- |
| **a K03 warp that needs more than one line of scales** (below) | the launch of `k_linear_u4` |
| full head, 2 to 4 rows | `k_linear_u4_rows` (open question in `tests/k03_int_mma`) |
| full head, 5 rows or more | `k_linear_u4_batch` |
| full head, columns not a multiple of 512 | `k_linear_decode` |
| K13's own screen | `k_head_screen` |
| draft on such a head | `k_rescore_mma` |
| draft with a confidence | `expf` |
| sampled draft | `k_pick_draw` |

## Run, and only linked

| File | Runs in a call with a result | Only linked |
| --- | --- | --- |
| `k03_linear.cu` | `spk_linear_launch`, INT4 `launch_tiles`, `launch_u4`, `k_linear_u4` | all other launchers and kernels |
| `k03_batch.cu` | `spk_linear_batch_takes`, a question on the CPU; its answer is no | `spk_linear_batch`, all kernels |
| `k04_fp8.cu`, `k13_screen.cu` | nothing | everything |
| `k13_head.cu` | `spk_k_head_screen`, `k_head_post` | |
| `l1_draft_screen.cu`, `head_rescore.cuh` | the four launches above | other row counts, `k_pick_draw`, `k_rescore_mma` |

The program does not link without `k03_linear.cu`, `k03_batch.cu` or `k04_fp8.cu`, and `check.py` requires the linker to name
what is missing. Nothing here says that a function which is only linked works.

## Which heads run: 512 columns to 9216 rows, 1024 to 4608, 1536 to 3072

`k_linear_u4` splits the columns between warps. A warp keeps the scales of four groups of 32 columns, one line, in shared
memory, and each lane overwrites its word when it goes on to the next line (`k03_linear.cu:291`). It reads words that other
lanes wrote (`:312`), and the source has no `__syncwarp()` between a read and the overwrite. The emulator runs lanes one
after another between synchronisations, so the logits then depend on the seed. With the refusal compiled out, `--falsify`
requires three different results for three seeds, for a head that is too wide, one that is too high, and one that needs two
rounds. Larger heads, so any of a real model's size, are refused for this reason. The fixture adds no barrier.

This is a question about the source and the emulator's model of a warp. It does not show that a GPU gets it wrong.

## What the fixture supplies

- One statement of `k03_linear.cu`, the `mma.sync` of u4 x s4, is in a temporary copy a call of `k03_int_mma::mma<4>`, which
  `tests/k03_int_mma` tests alone. Left as it is, it ends the process. All other inline PTX still does.
- `spk_launch` with the list of kernels, the log and the shared-memory regions; six `<<<...>>>` in temporary copies of L1 and
  its header, as in `tests/l1_route`.
- The switches of the merged wrappers `tests/k03_primitives/kernel.cpp`, `tests/k13_l1_route/head.cpp` and
  `tests/k13_screen_rows/screen.cpp`: `__noinline__`, and no L2 hints (`SPK_L2_HINTS=0`, `SPK_L2HINT_K03 0`).

## What this does not show

- The first line of scales is written, and the emulated `mma` is where the warp waits before it is read. That an `mma` orders
  shared memory in a warp is the emulator's model, not a documented promise.
- K03's product of scale and sum has at most 24 bits, so that it is fused with the addition cannot be seen in any result.
- `__shfl_down_sync`, `__syncthreads_or` and `__dsub_rn` run in no call with a result.
- Races between blocks or grids, timing, dependent launches, other epilogues of K03, and all heads refused above.
- No GPU ran. The heads are synthetic. This is no device parity and no coverage of a Sparkplug test.
