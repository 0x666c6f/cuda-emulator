# Votes and matches over a part of a warp

`__all_sync`, `__any_sync`, `__uni_sync` and `__ballot_sync`, and the two matches on `unsigned`, `unsigned long long`, `float` and `double`, for masks that are not the whole warp.

| File | What it has |
|---|---|
| `check.py` | 1,152 defined cases, and what must come out, counted lane by lane from the text of PTX |
| `kernel.h` | the one kernel, for nvcc and g++ |
| `reference.h` | the operations with a host thread for each lane, apart from the emulator |
| `manifest.json` | what a GB10 has to be asked: cases, builds, commands, a digest of what must come out for each operation. `gb10_sha256` is what one gave, from `golden.txt` |

**The cases:** one mask of all lanes, one group while the other lanes do not call, two to eight groups, single lanes and pairs, and masks that name lanes that have ended. A block takes four of them in turn, so a lane can be at the next call while its neighbours are at the last one.

**On a GB10** (`sm_121`, CUDA 13.5, 29 December 2026) all 884,736 words of the twelve operations are those of the lane count and of `reference.h`, bit for bit, in two runs of an `sm_121 -O3` build and one of an `sm_90 -O1` build. So a GB10 leaves out lanes that have ended, as PTX says. The control with a wrong mask gave other words for each operation, and as many as on the CPU.

**What is never sent to a GPU,** in three kinds:

| Kind | Calls |
|---|---|
| undefined, says PTX | the mask leaves out the lane that calls |
| never ends | lanes that wait for each other: half name all and half all but one, a ring, two groups that name a lane of each other |
| open | a lane is waited for, does something else and ends later. By the text of PTX the others then go on without it, but when it ends is not fixed |

**Controls:** `-DWRONG_MASK` takes lane 5 out of its group. All twelve operations are then judged wrong, by 58 to 9,108 of 73,728 words. `check.py` also makes sure that a mask with one lane more, one fewer, or all lanes changes what must come out for each operation.

## The emulator

All 72 pairs of an operation and a kind of case are right, without the race check and with it at `-O0` and `-O3`. All calls that are undefined or never end stop. The open ones go on when the lane has ended.

`falsify.py` runs all this with eight copies of the emulator that have one fault each. Exactly the operations and kinds that a fault touches must be wrong. CTest does not run it.

```sh
ctest --test-dir build -R '^partial_votes_' --output-on-failure --no-tests=error
python3 -IB tests/partial_votes/falsify.py
```
