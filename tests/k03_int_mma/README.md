# The u4 s4 and u8 s8 integer `mma`

`int_mma.h` has two tensor-core instructions on the CPU, for this test only:

| Call | Instruction |
| --- | --- |
| `k03_int_mma::mma<4>` | `mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32` with C = 0 |
| `k03_int_mma::mma<8>` | `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32` with C = 0 |

Each of the 32 lanes gives four registers of A and two of B, and gets four of D. `emu/` and the adapter are as before and still
refuse both instructions.

```sh
python3 -IB tests/k03_int_mma/check.py
```

It needs Linux, GNU C++17 and Python 3.12, and takes a few seconds. It needs no Sparkplug source and is not in CTest.

## What is checked

[PTX ISA 9.5](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html), section 9.7.16.5, gives the element of each
register field and D = A·B + C in s32. `check.py` calculates the dense product in Python and does its own packing by that text.

| Check | Expected |
| --- | --- |
| All 256 pairs of u4 and s4, in each of the 64 k-slots. All 65,536 pairs of u8 and s8, in one k-slot each, every slot used. Extremes, 64 random products each | Every value as the dense product |
| A call outside a kernel, with 31 lanes, or with another instruction in one lane | SIGABRT and the message |
| The seeded mutant: B read as unsigned | Exactly the predicted wrong values |

## Limits

- C is always zero. The largest sum is 32·255·128, so nothing here wraps. A nonzero C and `.satfinite` are not represented.
- The order of k comes from the PTX text alone: the same reordering in both A and B gives the same D, so no result can show it.
- No kernel runs here. Sparkplug `daa208b9` uses the two instructions in `k_linear_u4` and `k_linear_u4_rows`; this test says
  nothing about the results of either.
- Open question in Sparkplug's source: `k_linear_u4_rows` writes shared memory (`k03_linear.cu:493`, `498`) and reads words of
  other lanes (`:508`, `:509`) without a `__syncwarp()` in between. In a separate emulator run the unchanged kernel gave wrong
  results for 2, 3 and 4 rows. This is not resolved, and this test does not cover it.
- No GPU ran. Nothing here is parity with a device or coverage of a production route.
