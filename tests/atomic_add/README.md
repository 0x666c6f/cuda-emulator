# Unsigned atomic add

Define `CUDA_EMU_ATOMIC_ADD_U32` before including `cuda_builtins.h`.

CTest checks the old values and final sums of shared and global counters with
two blocks, two warps per block and three seeds. It checks refusal outside a
fiber, on null and misaligned pointers, in the shared guard and on weights.

The test does not model device memory ordering or concurrent blocks.
