# Clusters and distributed shared memory

The 16 cluster names of CUDA's `sm_90_rt.h` and clusters in the scheduler. The [scope page](../../docs/CUDA_SCOPE.md#clusters-and-distributed-shared-memory) says what is supported.

## The words of a GB10: `kernels.h`

nvcc and g++ compile the same kernels. [capture.cu](capture.cu) ran them on one NVIDIA GB10 (compute capability 12.1, nvcc 13.0.88, driver 580.196.07, `-arch=sm_121a -O3`, 2026-12-29), twice with equal bytes. [gb10.json](gb10.json) has the SHA-256 of each launch's words.
[check.py](check.py) runs the emulator in eight combinations of seed, block order, warp order and blocks at once. Every word is equal: 58 launches, 157,030 words.

| Kernel | What it holds |
|---|---|
| `k_place` | All indices, sizes and ranks, what the pointer functions say of shared, global and local addresses and of another block's, and both words of a multicast address. 12 shapes, two of them without a cluster |
| `k_exchange` | Every block reads from one block and writes to another, by loads and stores of 1, 2, 4, 8 and 16 bytes. Clusters of 1 to 8 and of 12 blocks, in one to three dimensions, blocks of 32 to 1,024 threads |
| `k_floats` | FP32 words of every kind, NaN payloads and subnormals among them, read from another block, and sums in the order of the ranks |
| `k_leave` | Warps, lanes and whole blocks that end before the barrier, or behind the arrival without a wait |
| `k_variables` | `__shared__` arrays of the kernel in another block |
| `k_chain` | Atomics in another block, and a word handed on behind cluster fences without a barrier |
| `k_split` | Work between arrival and wait, with the relaxed arrival and fences |
| `k_multicast` | One copy to several blocks. The device uses `cp.async.bulk` with a barrier object in inline PTX, the emulator a wrapper around `emu::cluster_multicast_target` |

**The wrong control:** one launch reads one block further in each round, on the GB10 too. `check.py` first makes sure that the comparison tells its words from the right ones.

What the GB10 did with launches, which the emulator follows: 1 to 8 blocks run, 9 to 12 only if the function allows a size that is not portable, and 13 to 16 are refused. Three zeros are no cluster, one zero is refused, and so is a cluster that does not divide the grid.
`__cluster_query_shared_rank` of a global or local address gave numbers without a meaning (0x20, 0x49); the emulator stops there.

## Which launches run: `launches.cpp`

[launches.txt](launches.txt) has what a GB10 did with 208 launches of an empty kernel, with the runtime of CUDA 13.5 and driver 580.196.07: widths 0 to 16 and none, with and without the size allowed for the kernel, blocks of 32 to 1,024 threads, grids that a cluster
does not divide, and shared memory up to 49,153 bytes. It is made from the capture of the occupancy queries. `launches.cpp` makes the same calls of `cudaLaunchKernelEx` and does not read that file. [launches.py](launches.py) compares.

| Launches | GB10 | Emulator |
|---|---|---|
| 130, among them every width to 8, widths 9 to 12 if allowed, and the default scheduling policy (attribute 5) | run | run: every thread comes by once, and each block has its place in its cluster |
| 36 with the portable cluster size mode (attribute 17), values 0, 1 and 2 | `cudaErrorInvalidValue` (1) | stop at the attribute |
| 28 of a width that is 0, too large or does not divide the grid | `cudaErrorInvalidClusterSize` (912) | stop at the size |
| **2 with 49,153 bytes of shared memory** | `cudaErrorInvalidValue` (1) | **run**, as the limit of 48 KiB that `cudaFuncSetAttribute` raises is not checked |
| 12 of a kernel with `__cluster_dims__` | 4 run, 8 are refused with 912 | left out: it does not compile |

The emulator stops where the GB10 returns an error, so the last error and the calls behind it are not compared.

## A preferred cluster dimension: `preferred.h`

nvcc and g++ compile the same kernel and the same list of 35 launches. [preferred.cu](preferred.cu) ran them on a GB10 (nvcc 13.5.79, driver 580.196.07, 2026-12-29), twice with equal bytes. Each block tells its indices and sizes, and which blocks it finds in its cluster
through distributed shared memory. [preferred.json](preferred.json) has the SHA-256 of these words and the kind of each part of the grid. [preferred.py](preferred.py) compares.

| Launches | GB10 | Emulator |
|---|---|---|
| 12 with a preferred size of 4 to 12, grids of 12 and 16 with 2 and 4 among them | the preferred clusters alone | the same words in five schedules |
| 7 with a size of 13 to 32 | the regular clusters alone | the same words in five schedules |
| 3 with three zeros | as without the attribute | the same words in five schedules |
| 3 of 192, 240 and 384 blocks with 1,024 threads | both kinds, as the device is full: 68 parts preferred and 28 regular | told which parts are regular, the same words in five schedules |
| 10 that are refused | 912 | stop |

- **The rule:** `preferred.py` works out what CUDA's header says for a block of either kind. Each record of the GB10 is one of the two, and never both in one part of the grid. Every launch is checked across five schedules covering all three block orders (`ascending`, `descending`, `seeded`) and all five warp orders (`legacy`, `ascending`, `descending`, `seeded`, `interleaved`), verifying block assignment, rank uniqueness within every cluster, and bit-exact output equality across schedules.
- **Regular clusters where the GB10 had room:** CUDA permits them, so 33 more configurations have them in all parts or in alternating parts (`Pr…`, `rP…`), each checked across all five schedules. They are held to the rule, as no device showed them.
- **Wrong ranks:** 8 bad-rank controls (swapped and duplicate ranks across all-preferred and mixed preferred/regular clusters) must be caught each time the test runs. `falsify.py` also injects a rank that is that of the next block.

**Do not capture sizes above 32 blocks.** With driver 580.196.07 these launches did harm on the GB10, although CUDA's header permits them. All had blocks of 32 threads and regular clusters of 2 blocks, unless said otherwise:

| Grid | Preferred | What happened |
|---:|---:|---|
| 96 | 48 | success, and 64 blocks left no result |
| 64, 128, 256 | 64 | success, and half of the blocks left no result |
| 128 | 128 | success, and 96 blocks left no result |
| 128, clusters of 4 | 64 | launched, then `cudaErrorLaunchFailure` (719), and no block left a result |

The launches behind the last one in that process failed too, as the context had ended, and say nothing about their sizes.

## `check.cpp`: 94 cases, on the CPU

- **All orders:** two blocks that write into each other's memory and meet give one result in all 336 orders of the blocks. Without the barrier the first 9 choices already give all three results that are possible.
- **The scheduler:** each block runs once, whole clusters are there at once, votes and variables stay with their block, and launches without clusters are as they were.
- **What must stop:** launches and attributes that are refused, and the wrong calls, waits that cannot end and writes to a block that has ended.

## `races.cpp`: 138 cases, on the CPU

What the barrier, the relaxed arrival and the fences of block, cluster and grid order, in shared memory of another block and in global memory, with 2, 3 and 8 blocks and three seeds.

`python3 -IB tests/cluster/falsify.py` builds the emulator with one of 35 faults each, and the named test finds every one. Four of them change the result of exactly 36 or 12 launches. CTest does not run it.

    nvcc -std=c++17 -arch=sm_121a -O3 tests/cluster/capture.cu -o capture && ./capture words.bin
    python3 -IB tests/cluster/check.py --record words.bin
