# Up shuffle

Manual CPU test of `__shfl_up_sync` in `emu/cuda_emu.h`. It is synthetic, maps to no consumer test and earns no coverage
credit. It needs GNU C++17 and Python, no CUDA toolkit and no Sparkplug checkout.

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
- **Running sum:** the loop over 1, 2, 4, 8, 16 that `l2_sparse_w2.cu` runs at lines 126 to 129, modulo 2^32. The test
  has its own copy of the loop and runs no consumer kernel.
- **Oracle:** `verify.py` works the words out with Python lists. The offsets 0 to 31 with the sum, and the high offsets,
  each have a frozen digest. It shares no code with the header.
- **Scope:** `double`, `long long`, `short` and `uint2` do not compile. Seven calls outside the scope each stop with the
  expected message, among them an xor shuffle by 32.
- **Faults:** fourteen, each in a copy of `cuda_emu.h`. Each must give its predicted first wrong word, lose exactly the
  predicted refusals and do what is predicted with 1, 33, 65 and so on. They are tried only when all else is right.

## Limits

These calls work on a device and stop here: a part of a warp in the mask, also when only those lanes make the call, and
an offset whose low five bits differ between the lanes of a warp. The xor, down and indexed shuffles still stop above 31.
The emulator does not notice lanes that meet at the same instruction from different iterations of a loop.

This says nothing about a GPU, timing or any consumer route. The test is not in CMake or CTest.
