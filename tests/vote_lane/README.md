# Votes where no lane runs, and lanes at different votes

`emu::warp_op` is behind every ballot, `__any_sync`, `__all_sync`, shuffle, `ldmatrix` and `mma`. It asks for a running lane before it copies an input, sets the function of the lane or yields. Before that check, a ballot with the
full mask on the host wrote through a null pointer, and one in a callback of the scheduler wrote over a suspended lane. Such a call has no defined end, so no program here makes one without the check:
`source.py` reads the text of the eighteen functions behind the votes, shuffles and matrix products, and CTest starts the others only when it passes.

`check.cpp` has the ballot with an `int`, `default.cpp` the one of API 1. They are one program of 107 cases, each in a process of its own:

| Cases | What | How it ends |
|---:|---|---|
| 5 | two launches, two blocks, three warps, eight rounds of ballot (both), any, all, xor and up shuffle, the block votes or, count and AND, and a ballot in both files at once, in five warp orders | runs: 30,816 words, one evaluation for each call |
| 1 | the same on two host threads at once | runs |
| 55 | those nine, `__syncwarp` and `__syncthreads` where no lane runs: on the host before and behind a launch, on a host thread that has no launch or that a lane started, and in a callback of the scheduler | stops, and no lane, function or number of launches has changed |
| 10 | both ballots with a part of the mask at the same places | stops with the message for the mask, as before |
| 1 | a stand-in that writes to the current lane first | 1 thing changed, so the comparison sees it |
| 28 | one lane of a warp at another of the six warp instructions than the others | stops, also where the answers agree |
| 2 | one lane at the ballot of the other file | runs |
| 1 | one lane with two ballots in a loop, the others with two in a row | runs: places are not told apart |
| 4 | a lane writes, the ballot in both files, a lane of the warp reads; in shared and global memory, with `__syncwarp` and without | stops with the race check if there is no `__syncwarp`, else runs |

`vote_lane_plain`, and `vote_lane_O0` and `vote_lane_O3` with the race check, print `107 cases, 0 not as declared`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target vote_lane_plain vote_lane_O0 vote_lane_O3 --parallel 1
ctest --test-dir build -R '^vote_lane_' --output-on-failure --no-tests=error
python3 -IB tests/vote_lane/verify.py
```

`verify.py` puts seven unsafe faults in a copy of the emulator, which `source.py` must find in the text, and nothing of them is built. Four faults that are safe to run are built with the race check and without it.

## Limits

- What meets is told by the address of the exchange function. Two votes at different places, or in different rounds of a loop, meet without a message. CUDA has no defined answer there.
- The two ballots share that address, and each vote and shuffle has one in a program and its [shared libraries](../ballot_library/README.md).
- The check is in an inline function, so objects of older headers keep the old one. Build all of the program again.
- An `mma` of `mma_exact.h`, `mma_s8.h` or `mxf4_emu.h` reads its operands before it comes to the check. A wrong pointer there can still end the process in another way.

These are CPU checks and say nothing about a device's order or time.
