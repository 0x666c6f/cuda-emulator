# A sum of squares against a GB10

A kernel adds up the ten slots of a row, takes the sum of squares of the result with `sq += acc * acc`, normalizes by it and
writes BF16. A compiler may fuse that line or round it twice. This test has a device's answer: two rows from a run on an NVIDIA
GB10 (`sm_121a`, nvcc 13.0.88, driver 580.196.07).

| Row in `rows.txt` | Column | GB10 | Two roundings |
| --- | --- | --- | --- |
| `prefill_row_109` | 686 | `3e0f` | `3e10` |
| `mxfp4_moe_row_15` | 309 | `3cbe` | `3cbf` |

The machine code of the kernel has one `FFMA R5, R12, R12, R5` for the line: the square is not rounded before it is added. With
that, all 1,536 words of `out` are the device's. With two roundings the sum of squares is one FP32 step smaller in the first row and
two in the second. In one column of each row the product then crosses the middle between two BF16 values, and that word is one step off.

`rows.txt` has the weight, the sum of each row's ten slots, and `out` as the GB10 wrote it. The sums are worked out from the
slots, whose bytes on the GB10 are known by the SHA-256 of the whole array: only FP32 additions, which round alike on both.

`check.cpp` repeats the kernel's steps from those sums on, with the line in both ways. `ctest` runs it.

Two rows show that this line is fused in this build. They show nothing about other lines, compilers or flags.
