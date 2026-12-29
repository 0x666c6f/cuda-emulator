# The u4 s4 and u8 s8 integer `mma`, and every matrix product where no lane runs

[mma_int.h](../../emu/mma_int.h) is opt-in and outside API 1. All 32 lanes of a warp call one of these with four registers of A, two of B and four of C, and get four of D. D may be C.

| Call | Instruction |
| --- | --- |
| `emu::mma_u4s4(d, a, b, c)` | `mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32` |
| `emu::mma_u8s8(d, a, b, c)` | `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32` |

The one with `s8.s8` is `emu::mma_s8` of [mma_s8.h](../mma_s8/README.md), with the same sum behind it. No inline assembly is redirected: a kernel's wrapper has to call the function.

```sh
python3 -IB tests/int_mma/check.py
```

It needs Linux, GNU C++17 and Python 3.12, and takes a few seconds. CTest runs it as `int_mma`.

## What is checked

[PTX ISA 9.5](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html), section 9.7.16.5, gives the element of each
register field and D = A·B + C in s32. `check.py` calculates the dense product in Python and does its own packing by that text.

| Check | Expected |
| --- | --- |
| All 256 pairs of u4 and s4, in each of the 64 k-slots. All 65,536 pairs of u8 and s8, in one k-slot each, every slot used. The extremes with C at 0 and at both ends of s32. 64 random products with a random C each | Every value as the dense product, modulo 2³² |
| Three copies of the emulator: B without its sign, no C, and the C of the other column | Exactly the predicted wrong values |
| 31 lanes, another instruction or another integer product in one lane, null for each pointer, an odd address | SIGABRT and the message |
| All ten matrix products of the emulator with null pointers, on the host and in a callback of the scheduler | SIGABRT and the message, before a pointer is read |

For the last row [`source.py`](../vote_lane/README.md) must first find the check in the text of each product. Otherwise nothing is built, because such a call has no defined end.

[The test of a shared library](../ballot_library/README.md) has the three integer products and the three of `mma_exact.h` on both sides.

## Limits

- `.satfinite`, `u8.u8`, `s8.u8`, `u4.u4`, `s4.u4` and `s4.s4` are not there.
- The order of k comes from the PTX text alone: the same reordering in both A and B gives the same D, so no result can show it.
- No kernel runs here, and no GPU. Nothing here is parity with a device.
