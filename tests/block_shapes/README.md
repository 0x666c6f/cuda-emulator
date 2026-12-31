# Blocks of any shape

A block has up to 1,024 threads in x, y and z (1,024, 1,024 and 64 at most). They are numbered x first, then y, then z. 32 that follow each other are a warp, so a warp can go over several rows, and the last one can have fewer than 32 lanes.

[shapes.cu](shapes.cu) runs on 24 shapes, from 1 × 1 × 1 to 10 × 10 × 10, in a grid of 3 × 2 blocks. Each thread writes its numbers, votes, shuffles, reductions, matches, a `__syncwarp` of part of a warp, shared memory behind `__syncthreads`, the three barriers that count, atomics, and its place in the groups of `cooperative_groups.h`.

| Part of `check.py` | What it holds |
|---|---|
| `replay` | The digests of a GB10 in [gb10.txt](gb10.txt), 20,640,960 bytes, in four orders of the blocks and warps, and with all blocks of the grid there at once |
| `races` | The same with the race check, which finds no race |
| `faults` | Three changes of the scheduler, one at a time |

**A lane that is not there:** CUDA leaves open what a shuffle reads from one. A GB10 gave 0 in all of 1,628,160 such reads, also after a kernel that had filled the registers of every thread, and so does the emulator. A lane that has ended is another case and still stops.

One GB10 (`sm_121a`, CUDA 13.5) gave the digests on 30 December 2026, twice the same. From this folder:

```sh
nvcc -O3 -std=c++17 -arch=sm_121a shapes.cu -o shapes && ./shapes a
python3 -IB check.py digests a      # the lines of gb10.txt
```
