# Races on `__shared__` variables

The [race check](../../docs/CUDA_SCOPE.md#opt-in-race-check-for-shared-memory) on arrays like `__shared__ float3 sums[16];`, which are not in the memory of the launch. Before, it said nothing about them.

- **`check.cpp`:** 28 kernels in five orders of the lanes, at `-O0`, `-O1` and `-O3`, and two about fences. Each one with a race must stop with `a data race in a __shared__ variable`. Its twin has a barrier, or keeps to its own bytes, and must run to the end with the right values.
- **The first kernel** adds up like `colorSums` in NVIDIA's sample `dxtc`: `sums[T] += sums[T ^ 8]` without a barrier between the reads and the writes. A device whose lanes go in step has the right sums, and here they were wrong without a word.
- **Also there:** variables of a function and of the file, single bytes, `memcpy`, atomics, the same variable in several blocks, that of another block of the cluster, block votes, and `blockIdx`, which the emulator keeps in the same kind of memory.
- **`falsify.py`** puts seven faults into the check and the headers, and each must be noticed.

All kernels are synthetic. No GPU ran.
