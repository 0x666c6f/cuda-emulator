# Block predicate count and AND

Define `CUDA_EMU_ENABLE_SYNCTHREADS_COUNT` or `CUDA_EMU_ENABLE_SYNCTHREADS_AND` before including `cuda_builtins.h`. Each is a switch of its own, like the
one for [OR](../syncthreads_or/README.md). Without them nothing changes, and a caller can have functions of these names.

The [CUDA synchronization contract](https://docs.nvidia.com/cuda/archive/12.6.0/cuda-c-programming-guide/index.html#synchronization-functions) makes both a
block barrier. The count is the number of threads whose predicate is not zero. AND is nonzero exactly when all are; the emulator returns 1 or 0.

Each macro expansion has state of its own, so another operation or another place in the source shares none. The scheduler checks place, participants and
generation of the barrier before anyone goes on, and only then is the result read. Blocks run one behind the other, and the last arrival leaves the state empty.

| Check | What it compares |
|---|---|
| `block_votes values` | 82,944 results: two blocks of 32, 96 and 1,024 threads, six rounds, both operations, warp orders ascending, descending and interleaved:17. The rounds are none, all, first, last, all but the last, none. Votes are nonzero numbers of both signs. Each thread sees what all threads wrote before the vote, and evaluates each predicate once |
| `block_votes sites` | 2,688 results: count, AND and OR at seven places directly behind each other, two of them with a vote inside the predicate |
| 16 refusals | outside a running block: the host and the callback of a warp instruction. A missing thread, and one that ends after a complete vote. One thread at another place of the same operation, at a plain barrier, at the other operation, or at OR |
| `verify.py` | each name disabled, disabled beside the others, defined by the caller, and enabled. Five copies of the header with one fault each, with the first wrong result: only warp zero votes, raw predicates are added, AND is an OR, AND is the count, votes are kept |
| `races.cpp` | 151 cases with the race check, see below |
| `hosts.cpp` | two host threads at the same votes, and predicates that are no `int`, see below |

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target block_votes syncthreads_or --parallel 1
ctest --test-dir build -R '^(block_votes_|(reject_)?syncthreads_(or|count|and)_)' --output-on-failure --no-tests=error
python3 -IB tests/block_votes/verify.py
cmake --build build --target block_vote_races_O0 block_vote_races_O3 block_vote_races_off --parallel 1
ctest --test-dir build -R '^block_vote_races_' --output-on-failure --no-tests=error
python3 -IB tests/block_votes/races.py
```

## As an order of memory

`races.cpp` compares both votes with OR and with the plain barrier, in shared memory and in registered global memory. Every case is a process of its own, at `-O0` and at `-O3`.

| Cases | Kernel | How it ends |
|---:|---|---|
| 15 | two blocks of 96 threads, four rounds at the same places. Each thread writes a tag to both memories, votes, reads the tags of two other warps and votes again. Rounds in which no thread votes yes are part of it. Each kind alone, and all four in turn, in three warp orders | runs: 4,608 raw words, and 2,304 checked accesses in each memory |
| 24 | one thread writes, a thread of another warp reads, three times, with a vote of nobody between | runs: three raw words and six checked accesses |
| 12 | a launch ends with a write, and in the next one another thread reads the word first | runs: the history of a launch ends with it |
| 100 | the same two threads, with both accesses before the barrier, the read in the predicate, both behind the barrier, only `__syncwarp` between them, both in a block or a launch that comes behind one with six barriers, or in two blocks | SIGABRT at the second access. The whole message is compared, but for the code addresses |

It prints `151 cases, 0 not as declared`. `block_vote_races_off` is the same file without the race check: there the 100 kernels come back.
`races.py` builds four cores with one fault each: the race check is not told of block barriers (87 wrong), count and AND wait for the warp alone (41), a block keeps the order of the one before
(32), and a launch keeps the global accesses of the one before (12).

## Two host threads

Each host thread that launches has votes of its own. `block_vote_hosts hosts` runs 40 launches on each of two, with blocks of 128 and of 64 threads, at the same places in the source: count, AND, OR, and any, all and
the ballot of a warp. The two never have the same votes at the same time.

They take turns, and hand over inside each vote, when 80 of the 128 or 48 of the 64 threads have come to it. So the votes overlap in the same way every time: 3,840 turns, and at all but the first the other host is in the middle of a
launch. Only one of them runs at a time, so a state that both use is no data race, and gives the same wrong numbers in every run.

| Votes | Turns | Words of the two hosts | Unlike |
|---|---|---|---|
| the emulator's | inside | 245,760 and 122,880 | 0 and 0 |
| a copy in the test with one state for both hosts | between the votes | the same | 0 and 0 |
| that copy | inside | the same | 71,680 and 35,840: no block vote comes to its end, and each says 0 |

`block_vote_hosts types`: 0.5f, -0.75f and `1LL << 32` are converted to `int`, are 0 and vote no. 1.5f and `(1LL << 32) + 2` vote yes. Count, AND, OR, any and all, 1,600 words.

`hosts.py` compares every line, with the header as it is and with six faults: one state for all host threads, and a `bool` for the predicate. It also tries a comma in the predicate: the block votes are macros of one argument, so
`__syncthreads_count(pick<1, 2>(x))` does not compile here, and `__syncthreads_count((pick<1, 2>(x)))` does.

```sh
cmake --build build --target block_vote_hosts --parallel 1
ctest --test-dir build -R '^block_vote_(hosts|types)$' --output-on-failure --no-tests=error
python3 -IB tests/block_votes/hosts.py
```

## Limits

- **All threads must take part.** On a device a thread can end before the others vote. Here that launch stops.
- Threads that skip different rounds of a loop at one place, but arrive equally often, are not found, as for every block barrier here.
- These are CPU checks of results. They say nothing about a device's memory order or time.
