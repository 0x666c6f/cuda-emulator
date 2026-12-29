# Named barriers

`__barrier_sync(id)` and `__barrier_sync_count(id, count)` of `sm_30_intrinsics.h`. [What the emulator does](../../docs/CUDA_SCOPE.md#opt-in-named-barriers).

| File | What it has |
|---|---|
| `kernels.h` | nine kernels that keep the rules, and one that a GB10 refuses. nvcc and g++ compile the same text |
| `golden.h` | the words of one GB10 for the nine, the same in three runs of two builds (`sm_121 -O3`, `sm_90 -O1`) |
| `check.cpp` | 27 cases that the reference runs too, 9 that only a scheduler has to see to, and 11 more under the race check |
| `reference.h` | the barriers once more, from the text of PTX: every thread of a block is a host thread. It shares nothing with the emulator |

## What must happen

| Kernels that end with the GB10's words | |
|---|---|
| `full`, `full_from_memory` | all 128 threads at each of the 16 barriers in turn, also one whose number comes from memory |
| `with_syncthreads` | `__syncthreads()` is barrier 0, and meets `__barrier_sync(0)` |
| `places` | one barrier at different places in the source, also for lanes of one warp |
| `pairs`, `three_and_one` | groups at barriers of their own, with other numbers of rounds, and 32, 64 and 96 threads |
| `other_pairs` | one barrier for other pairs in turn |
| `chain` | a warp that meets the one before it and the one behind it |
| `some_leave` | lanes and a warp that have ended are not waited for |

| Must stop | Why |
|---|---|
| barrier 16 or above | PTX has 0 to 15 |
| a count of 33, of 16, or above the block's | PTX takes multiples of the warp size, and no more can come |
| a count of 0 | PTX leaves it open for a barrier that waits. To stop is this project's choice |
| some warps with a count and some without, also where the numbers are the same (`count_and_none`) | **a GB10 ends the kernel with an illegal instruction.** PTX only says that warps use the same count |
| warps with counts of 64 and 96, lanes of a warp with two counts or at two barriers | PTX: the same barrier name and count, and a whole warp at one instruction |
| too few or too many warps for a count, a round too many, warps that wait at two barriers for each other, a count of all when a warp has ended | nobody is left who could come |
| a call outside a kernel | as all of the emulator's barriers |

Under the race check, those who met are in order and nobody else is: not the other pair, not another block, and not what comes behind the barrier. An order is handed on by a warp that meets two others, but not backwards.

The invalid cases were not run on the GPU, but for `count_and_none`, which was thought to be valid. The outcomes of the race cases are from PTX's text and were not run against an implementation.

## The emulator

It gives the GB10's words for all nine kernels, and is as declared in all 36 cases, and in all 47 with the race check, in every warp order that was tried. The nine for the scheduler: warps that look for what others do behind their barrier, a warp that ends while others wait, and the barrier of a cluster between two of these.

`falsify.py` runs this with twelve copies of the emulator that have one fault each, and in each the cases it is meant for are wrong. CTest does not run it.

```sh
ctest --test-dir build -R '^named_barriers_' --output-on-failure --no-tests=error
python3 -IB tests/named_barriers/falsify.py
nvcc -std=c++17 -O3 -arch=sm_121 tests/named_barriers/device.cu -o gpu && ./gpu pairs
```
