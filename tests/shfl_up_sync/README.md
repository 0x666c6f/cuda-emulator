# Up shuffle

CPU test of `__shfl_up_sync` in `emu/cuda_emu.h`. It is synthetic. It needs GNU C++17 and
Python, and no CUDA toolkit.

```sh
python3 -IB tests/shfl_up_sync/verify.py
```

## The rule

The [PTX manual](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) gives lane i of `shfl.sync.up.b32`
the 32 bits of lane i - offset, or its own where that is before lane 0. Nothing wraps around and nothing is zeroed. The
offset is the low five bits of the operand (`bval[4:0] = b[4:0]`): 32 and 64 act as 0, 33 as 1, 63 and -1 as 31.

## What it checks

- **Values:** two blocks of two warps, every offset from 0 to 31, as `int`, `unsigned` and `float`, for three scheduler
  seeds. The words include large integers, signaling NaNs and negative subnormals, so a conversion would show.
- **High offsets:** the same for every offset from 32 to 95 and for -1, -31, -32, the smallest and the largest `int`,
  256, 65537 and 2^30. One warp also gives 1, 33, 65 and so on, one from each lane, which all act as 1.
- **Running sum:** the loop over 1, 2, 4, 8, 16 that makes a running sum of a warp, modulo 2^32.
- **Oracle:** `verify.py` works the words out with Python lists. The offsets 0 to 31 with the sum, and the high offsets,
  each have a frozen digest. It shares no code with the header.
- **Scope:** `short` and `uint2` do not compile. Three calls each stop with the expected message: a mask without the lane
  that calls, a lane that is read and has ended, and lanes at two instructions.
- **Faults:** twelve, each in a copy of `cuda_emu.h` or, for the exchange itself, of `cuda_emu.cpp`. Each must give its predicted first wrong word, lose exactly the
  predicted refusals and do what is predicted with 1, 33, 65 and so on. They are tried only when all else is right.

## Limits

Parts of a warp, widths, 64 bits and offsets that differ between lanes are in [partial_shuffles](../partial_shuffles/README.md).
The emulator does not notice lanes that meet at the same instruction from different iterations of a loop.

This says nothing about a GPU or timing. CTest runs all but the faults, with the library of the build: each fault needs
the emulator built again.
