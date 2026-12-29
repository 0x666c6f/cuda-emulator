# Warp votes: any and all

Define `CUDA_EMU_ENABLE_ANY_SYNC` for `__any_sync`, or `CUDA_EMU_ENABLE_ALL_SYNC` for `__all_sync`, before including `cuda_builtins.h`. Without them nothing changes, and a caller can have functions of
these names.

[CUDA](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#warp-vote-functions) compares the predicate of each thread in the mask with zero and gives all of them one
answer, nonzero if one or more, or all, are not zero. All threads in the mask that have not ended must make the same call with the same mask. The votes order no memory.

| | CUDA | Here |
|---|---|---|
| Mask | the threads that take part | the same: see [partial votes](../partial_votes/README.md) |
| A thread of the mask that has ended | is left out | is left out |
| Answer | zero or nonzero | 0 or 1 |
| Lanes at different votes | undefined | stops, also where the answers agree |
| Lanes at the same vote at different places in the source | | runs: not told apart, as with the ballot |

`check.cpp` has 51 cases, each in a process of its own:

| Cases | What |
|---:|---|
| 5 | two blocks of three warps in five warp orders. Eight sets of lanes vote yes, in each round another one in each warp, with nonzero numbers of both signs. 5,184 words: both answers and the ballot, one evaluation for each call, and a number of calls that differs from warp to warp |
| 24 | calls that stop. On the host, there with a wrong mask too, behind a launch, in a callback of the scheduler, and with a mask without the lane: these stop before the lane changes. A lane with another mask than the others. A lane at the block barrier, the other vote (all yes, and all no), the ballot or `__syncwarp` |
| 4 | a lane that has ended, or that votes alone and then ends: the others go on without it |
| 2 | the same vote at two places runs |
| 16 | one lane writes and one of its warp reads, in shared or registered global memory: a vote alone between them, in both directions, and a vote with `__syncwarp` before or behind it |

It prints `51 cases, 0 not as declared` in all three builds. `warp_votes_plain` has no race check: there the 16 run, and the read finds the write behind a vote, because the lanes meet at it. `warp_votes_O0` and
`warp_votes_O3` have it, and the eight with a vote alone stop with a data race.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target warp_votes_plain warp_votes_O0 warp_votes_O3 --parallel 1
ctest --test-dir build -R '^warp_votes_' --output-on-failure --no-tests=error
python3 -IB tests/warp_votes/verify.py
```

`verify.py` also tries each name disabled, disabled beside the other one, defined by the caller and enabled, and eight copies of the header and `cuda_emu.cpp` with one fault each. These are CPU checks and say nothing about a device's order or time.
