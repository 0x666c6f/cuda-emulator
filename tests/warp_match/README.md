# The warp matches

`__match_any_sync` and `__match_all_sync` on eight types: the 16 declarations of CUDA's `sm_70_rt.h`. The [scope page](../../docs/CUDA_SCOPE.md#opt-in-warp-matches) says what is supported. The test runs on the CPU. A GB10 confirmed a few of these words with [`device.cu`](../partial_warp/device.cu).

| What | How much |
|---|---:|
| The masks and the `pred` of every lane against `check.py`, which works them out from CUDA's documentation with Python's integers | 1,024 cases of two warps, 1,875 different masks, 16 declarations, 5 warp orders: 7,864,320 words |
| Calls that must stop, groups that must meet, and what orders memory | 76 cases, each in a process of its own |

The values are few, so that lanes match: they differ in one half of 64 bits, in the sign of a zero, or in the bits of a NaN. They are the same for all lanes, for all but one, or drawn from two, four or eight. The masks are those of the [reductions](../warp_reductions/README.md).

Not supported, as there: a lane of the mask that has ended stops the launch, where CUDA leaves it out. Two types of one size meet, as they are one instruction in PTX, and so does one function at two places in the source.

The faults are in `tests/warp_reductions/falsify.py`.
