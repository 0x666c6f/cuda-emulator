# Shuffles over a part of a warp

`__shfl_sync`, `__shfl_up_sync`, `__shfl_down_sync` and `__shfl_xor_sync` on `unsigned`, `float`, `unsigned long long` and `double`, for masks that are not the whole warp, widths below 32 and lanes that have ended.

| File | What it has |
|---|---|
| `check.py` | 1,952 defined cases for each of the four ways, and what must come out, from the lane that each lane reads |
| `kernel.h` | the one kernel, for nvcc and g++ |
| `reference.h` | the pseudocode of `shfl.sync` in PTX with a host thread for each lane, apart from the emulator |
| `manifest.json`, `golden.txt`, `golden_edges.txt` | the commands and digests, and what a GB10 gave |

**A lane that reads one outside its group has no defined result.** So the groups are made for each way: any lanes for an index, chains with one step for up and down, sets closed under the operand for xor. Lanes that have ended are never read. Each kind of case has lanes that read another one; for up and down in pairs these are few (68 and 103 of 4,096).

**Two sets of cases.** The first, 1,024, has random groups. The second, 928, has the edges:

| Kind | What |
|---|---|
| sweep | all lanes, each of the six widths with each operand from 0 to 63 |
| edge lanes | only the first and the last lane of each part, two lanes on both sides of an edge, or one lane |
| own operands | random groups at each width, and each lane has an operand of its own |
| edge lanes ended | the same, and lanes at the edges of parts have ended |

**On a GB10** (`sm_121`, driver 580.196.07, 29 December 2026) all 1,998,848 words of the 16 operations (1,048,576 and 950,272) are those of `check.py` and of `reference.h`, in two runs of an `sm_121 -O3` build of CUDA 13.5 and one of an `sm_90 -O1` build of 13.0. Four things that a reader may not expect, and that are so there:

- Only the low five bits of an operand count, also for up, down and xor.
- Up, down and xor take the operand of each lane by itself. CUDA's guide does not say so, but PTX works out each lane alone.
- With a width below 32 an index is taken modulo the width, within the lanes of its own part.
- An xor that leaves its part upwards gives the lane its own value. One that leaves it downwards reads the lower part.

**The control,** `-DWRONG_LANE`, reads another lane that takes part, so it is defined too. It must give exactly the words of those lanes, and did on the GB10 and in the reference. Judged as right shuffles, 17,792 to 44,661 of 65,536 words of an operation are unlike, and in the second set 14,178 to 45,978 of 59,392.

**Never sent to a GPU:** 11 calls that are undefined and two that never end. `reference.h` stops at all of them, and so does the emulator.

## The emulator

All 192 pairs of an operation and a kind of case are right, without the race check and with it at `-O0` and `-O3`, and all calls that are undefined or never end stop. In up, down and xor 523, 522 and 399 of the 928 edge cases have lanes with different operands in one group.

`falsify.py` runs all this with twelve copies of the emulator that have one fault each. Exactly the operations that a fault touches must be wrong. Three of them give all lanes the operand of the first one, in a group or in a whole warp, and only the kinds with operands of their own notice it. CTest does not run it.

```sh
ctest --test-dir build -R '^partial_shuffles_' --output-on-failure --no-tests=error
python3 -IB tests/partial_shuffles/falsify.py
```
