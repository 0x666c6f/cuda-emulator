# K13 full head: launcher and `k_head_post`

[check.py](check.py) runs Sparkplug's `spk_k_head_screen` and its kernel `k_head_post`
(`crates/sparkplug-cuda/kernels/k13_head.cu`, with `argmax.cuh`), unmodified, on the CPU emulator.

* `atomicOr` is the core's opt-in `SPARKPLUG_EMU_ATOMIC_OR_U32`. K13 brings no replacement: on a core without
  it, each command below says `UNRESOLVED DEPENDENCY`, runs no case and exits 4.
* The three launchers of other kernels that K13 calls are **stubs** in [launch.cpp](launch.cpp). They record the
  call and, for K03, store made-up logits. They say nothing about the results of those kernels.

```sh
nice -n 15 python3 -B tests/k13_head_post/check.py "$SPARKPLUG"              # 0: all bytes match
nice -n 15 python3 -B tests/k13_head_post/check.py "$SPARKPLUG" --falsify    # 0: all broken copies caught too
nice -n 15 python3 -B tests/k13_head_post/check.py "$SPARKPLUG" --link-gate  # 4: open, see below
```

`$SPARKPLUG` is a checkout with the seven source digests in `check.py`; it is only read. Fault copies go to a
temporary folder. CTest does not run this: CI has no Sparkplug checkout.

## What the arguments become

| `SpkHeadArgs` | Goes to |
| --- | --- |
| `head`, `x`, `logits`, `ctl`, `rows`, `row_sel` | `spk_linear_launch(rt, &l, "K13", true)` with `SPK_EPI_F32`, all else zero. Its error ends the call. |
| `logits`, `head.n`, `rows`, `row_sel`, `ctl` | `k_head_post`, which runs if there is a `ctl` or an ARGMAX |
| `shortlist`, `argmax_out` | the kernel with ARGMAX, null without |
| `argmax_stride` | bytes between picks, 0 becomes 4. The pick of a commit row goes to `commit_row * stride`. |
| ARGMAX | one block of 1024 threads. Otherwise 32 blocks for each started 262,144 logits, one per SM at most. |
| SCREEN or RESCORE | after the full head, or alone, `spk_head_q2_screen`; tagged `SPK_M2_HEAD_DRAFT`, only `spk_m2_draft_head_screen` |

The launch is `spk_launch`, so K13's post needs no `spk_launch_alone`.

## Checks

35 cases: ties, zeros of both signs, NaN and infinities, shortlist, strides, commit rows between rows that are
not finite, faults in the last logit and the last block, flags set before, 64 blocks, every route and refusal.
Each compares the status, the error text, the order of the launches, K03's arguments, the grid, and the
logits, picks and control block with 512-byte guards. `check.py` computes the bytes from the definition in
`sparkplug-core/src/reference/k13.rs`; their digests are literals. Two fills and three orders of the warps.

`--falsify` builds 22 broken copies. For 21 the wrong cases, the first wrong word of each and its value are
predicted. The last drops the barrier in front of the picks of the warps, and what it breaks depends on the
order: each run must have wrong picks and nothing else wrong.

## The link gate is separate, and open

| Stub | Waits for |
| --- | --- |
| `spk_linear_launch` | `k03_linear.cu` and what it links |
| `spk_head_q2_screen` | `k13_screen.cu` |
| `spk_m2_draft_head_screen` | `l1_draft_screen.cu` |

`--link-gate` builds without them. It exits 4 while only these are missing, 0 when K13 links, 1 for anything else.
It takes the object files of those kernels as further arguments.

## Not shown

* The logits are made up. K03 and both screens are not tested. K13 ignores the old word that `atomicOr`
  returns, so only the core's own tests check it.
* Blocks run one after the other, so no two blocks race for `flags_out`.
* `red` is a `__shared__` array inside the kernel, which the emulator keeps in thread-local storage: no poison
  and no bounds check there.
* No device, stream, timing or engine. The case earns no production coverage.
