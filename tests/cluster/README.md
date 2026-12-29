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

What the GB10 did with launches, which the emulator follows: 1 to 8 blocks run, 9 and 12 only if the function allows a size that is not portable, and 16 is refused. Three zeros are no cluster, one zero is refused, and so is a cluster that does not divide the grid.
`__cluster_query_shared_rank` of a global or local address gave numbers without a meaning (0x20, 0x49); the emulator stops there.

## `check.cpp`: 73 cases, on the CPU

- **All orders:** two blocks that write into each other's memory and meet give one result in all 336 orders of the blocks. Without the barrier the first 9 choices already give all three results that are possible.
- **The scheduler:** each block runs once, whole clusters are there at once, votes and variables stay with their block, and launches without clusters are as they were.
- **What must stop:** 12 launches and attributes, and the wrong calls, waits that cannot end and writes to a block that has ended.

## `races.cpp`: 108 cases, on the CPU

What the barrier, the relaxed arrival and the fences of block, cluster and grid order, in shared memory of another block and in global memory, with 2, 3 and 8 blocks and three seeds.

`python3 -IB tests/cluster/falsify.py` builds the emulator with one of 21 faults each, and the named test finds every one. CTest does not run it.

    nvcc -std=c++17 -arch=sm_121a -O3 tests/cluster/capture.cu -o capture && ./capture words.bin
    python3 -IB tests/cluster/check.py --record words.bin
