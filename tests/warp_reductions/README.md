# The warp reductions

`__reduce_add_sync`, `__reduce_min_sync` and `__reduce_max_sync` on `unsigned` and `int`, and `__reduce_and_sync`, `__reduce_or_sync` and `__reduce_xor_sync` on `unsigned`: the nine declarations of CUDA's `sm_80_rt.h`. The [scope page](../../docs/CUDA_SCOPE.md#opt-in-warp-reductions)
says what is supported. The test runs on the CPU. A GB10 confirmed a few of these words with [`device.cu`](../partial_warp/device.cu).

| What | How much |
|---|---:|
| The words of every lane against `check.py`, which works them out from CUDA's documentation with Python's integers | 2,048 cases of two warps, 3,667 different masks, 9 declarations, 5 warp orders: 5,898,240 words |
| Calls that must stop, groups that must meet, and what orders memory | 112 cases, each in a process of its own |

- **Masks:** the whole warp, any two halves, up to four groups, pairs, each lane alone, one group with the other lanes absent, and all but one lane. The groups of a warp run at the same time.
- **Words:** random ones, the edges of `int` and `unsigned`, small ones of both signs, and one word for the whole warp.
- **Memory:** a reduction between a write and a read is a data race under the race check. `warp_reductions_plain` has no race check, and there the two run.

| Not supported | What happens | CUDA |
|---|---|---|
| a lane of the mask that has ended, or waits at the block barrier | stops | leaves out one that has ended |
| lanes of a mask at another operation, or with another mask | stops | undefined |
| lanes of a mask at the same operation on `unsigned` and on `int` | stops | undefined |
| a mask without the caller | stops | undefined |
| the same operation at different places in the source | runs: not told apart | |

`python3 -IB tests/warp_reductions/falsify.py` runs all of this with nine copies of the emulator that have one fault each, and the [matches](../warp_match/README.md) with four. Each must be found where it is meant to. Then one half of a warp reduces in a program and the other half in its shared library,
with shown names, with hidden names and with `-Bsymbolic`. CTest does not run it.
