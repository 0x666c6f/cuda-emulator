# The draft head's screen (L1), launcher to pick

`check.py` runs `spk_m2_draft_head_screen` of Sparkplug's `l1_draft_screen.cu` on the CPU emulator: `k_q2_screen<2>`,
`k_q2_select`, `k_rescore_u4` and `k_pick`, launched by the consumer's own launcher. It needs a Sparkplug checkout with
the nine pinned files, for example `daa208b9`. It is run by hand; CMake and CTest do not know it.

```sh
nice -n 15 python3 -IB tests/l1_route/check.py SPARKPLUG_ROOT [--falsify | --gate]
```

Five calls of two entries, a [32 x 512] head, two fills and three warp orders. `check.py` packs the tensors and works
out every output byte from the definition; all numbers are small integers, so no rounding or order is involved. Inputs
and expected bytes have frozen digests. `--falsify` adds four broken copies, one for each kernel.

## What the core lacks

The route calls no launcher of another kernel. `spk_linear_launch` is not needed. With the opt-ins for `atomicAdd`,
`atomicOr`, `__dadd_rn`, `__dmul_rn` and `__longlong_as_double`, and with `fsub_rn.h`, this is what is left:

| Name | Needed at | Here |
| --- | --- | --- |
| six `<<<...>>>` | `l1_draft_screen.cu` 522, 595, 629, 632; `head_rescore.cuh` 272, 278 | `spk_launch` in a temporary copy |
| `short2`, `make_short2` | `head_rescore.cuh` 78, 100, 101, 130 | the fixture's own |
| `__noinline__` | `sampler_math.cuh` 14 | the fixture's own |
| `__shfl_down_sync` | `l1_draft_screen.cu` 355, 372 | stops the process |
| `__syncthreads_or` | `l1_draft_screen.cu` 357, 374, 448 | stops the process |
| `__dsub_rn` | `sampler_math.cuh` 22 | stops the process |

`--gate` leaves them out one at a time and exits 4 while the compiler misses exactly these. When the core gets one, take
the fixture's out.

## What this does not show

- **Refused, with no result:** a draft with a confidence (`__shfl_down_sync`), any sampled draft (`__syncthreads_or`, and
  behind it `__dsub_rn`), and heads that take `k_rescore_mma`. The check requires each refusal by name.
- Rounding: the Q2 step is 1, the offset 0, the INT4 scale 1. Non-finite exact logits, `k_q2_screen` for 1, 3, 4 or 8
  rows, and calls without `ctl`, shortlist or `entry_rows` are not run either. `tests/l1_validation` has the refused arguments.
- `expf`, which the confidence takes from the C library here, would not be CUDA's even once that route runs.
- `<<<...>>>` and `spk_launch` differ on a device in the attribute for dependent launches. The emulator runs grids one
  after the other and sees neither that nor a race between them.
- No GPU ran. This is no device parity and no coverage of a Sparkplug test.
