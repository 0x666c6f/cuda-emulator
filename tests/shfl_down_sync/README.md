# Down shuffle

Manual CPU test of the opt-in `__shfl_down_sync` in `emu/cuda_emu.h`. It is synthetic. It needs
GNU C++17 and Python, and no CUDA toolkit.

```sh
python3 -IB tests/shfl_down_sync/verify.py
```

## The rule

For a full mask, width 32 and a uniform offset from 0 to 31, the CPU emulator returns the word from
lane i + offset if that lane exists. Otherwise lane i keeps its own word. It rejects offsets above 31
before selecting a lane. The test samples 32, 33 and -1 converted to UINT32_MAX. It makes no device claim.

## What it checks

- **Values:** two blocks of two warps, every delta from 0 to 31, as `int`, `unsigned` and `float`, for three scheduler
  seeds. The words include large integers, signaling NaNs and negative subnormals, so a conversion would show.
- **64 bits:** `long`, `long long`, their unsigned forms and `double` move as their two words do, for every delta.
- **Reduction:** the loop over 16, 8, 4, 2, 1 that reduces a warp to one value, with rounding that
  depends on the order.
- **Oracle:** `verify.py` works the words out with Python lists and has the digest of the result frozen. It shares no
  code with the header.
- **Scope:** without the switch the name does not exist. `short`, `char`, `bool`, `uint2` and pointers do not compile. Nine
  calls outside the scope each stop with the expected message.
- **Faults:** thirteen, each in a copy of `cuda_emu.h` or, for the exchange itself, of `cuda_emu.cpp`. Seven change the lane or the value and must give their predicted
  first wrong word. Four remove a check and one rejects only the two previously tested
  high offsets, and one moves only the low word of 64 bits. Each must lose exactly its predicted set of refusals.

## Limits

The refusal cases cover two partial masks, width 16, three large offsets, differing offsets,
an absent lane and mixed instructions. The signed call also has a compile-time return type check.

As for the other warp instructions, the emulator does not notice lanes that meet at
the same instruction from different iterations of a loop.

This says nothing about a GPU or timing. The test is not in CMake or CTest.
