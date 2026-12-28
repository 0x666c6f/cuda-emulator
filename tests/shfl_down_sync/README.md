# Down shuffle

Manual CPU test of the opt-in `__shfl_down_sync` in `emu/cuda_emu.h`. It is synthetic. It needs
GNU C++17 and Python, and no CUDA toolkit.

```sh
python3 -IB tests/shfl_down_sync/verify.py
```

## The rule

`nvcc` turns `__shfl_down_sync(mask, value, delta, width)` into `shfl.sync.down.b32` with c = `((32 - width) << 8) | 31`,
so 31 at width 32. The [PTX manual](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html) then gives lane i
the 32 bits of lane i + delta, or its own where i + delta is past lane 31. Nothing wraps around and nothing is zeroed.

## What it checks

- **Values:** two blocks of two warps, every delta from 0 to 31, as `int`, `unsigned` and `float`, for three scheduler
  seeds. The words include large integers, signaling NaNs and negative subnormals, so a conversion would show.
- **Reduction:** the loop over 16, 8, 4, 2, 1 that reduces a warp to one value, with rounding that
  depends on the order.
- **Oracle:** `verify.py` works the words out with Python lists and has the digest of the result frozen. It shares no
  code with the header.
- **Scope:** without the switch the name does not exist. `double`, `long long`, `short` and `uint2` do not compile. Eight
  calls outside the scope each stop with the expected message.
- **Faults:** eleven, each in a copy of `cuda_emu.h`. Seven change the lane or the value and must give their predicted
  first wrong word. Four remove a check and must lose the refusal that it gives.

## Limits

These calls work on a device and stop here:

- part of a warp in the mask, also when only those lanes make the call
- a width of 2, 4, 8 or 16
- a delta above 31, which a device takes modulo 32
- a delta that differs between the lanes of a warp

The 64-bit types of CUDA are absent. As for the other warp instructions, the emulator does not notice lanes that meet at
the same instruction from different iterations of a loop.

This says nothing about a GPU or timing. The test is not in CMake or CTest.
