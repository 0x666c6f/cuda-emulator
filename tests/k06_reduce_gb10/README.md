# The K06 slot reduction against a GB10

The other tests of `sq += acc * acc` in Sparkplug's `k_expert_reduce` say how a build of it rounds, not how a device does. This
one has a device's answer: two rows from a run on an NVIDIA GB10 (`sm_121a`, nvcc 13.0.88, driver 580.196.07) of the frozen batch
HB1 wave 1 of IH-337, Sparkplug `daa208b9`.

| Row in `rows.txt` | Call of the batch | Column | GB10 | Two roundings |
| --- | --- | --- | --- | --- |
| `w25_prefill_ring_row_109` | 334, `spk_k_w25_prefill` through the ring; call 333 without the ring has the same row | 686 | `3e0f` | `3e10` |
| `mxfp4_moe_row_15` | 406, `spk_k_mxfp4_moe`; call 407 with packed scales has the same row | 309 | `3cbe` | `3cbf` |

The machine code of the kernel has one `FFMA R5, R12, R12, R5` for the line: the square is not rounded before it is added. With
that, all 1,536 words of `out` are the device's. With two roundings the sum of squares is one FP32 step smaller in the first row and
two in the second. In one column of each row the product then crosses the middle between two BF16 values, and that word is one step off.

`rows.txt` has the weight, the sum of each row's ten slots, and `out` as the GB10 wrote it. The sums are worked out from the
batch's `y`, whose bytes on the GB10 are known by the SHA-256 of the whole array: only FP32 additions, which round alike on both.

`check.cpp` repeats the kernel's steps from those sums on; `ctest` runs it without a Sparkplug checkout. The same rows go through
the unchanged `k06_experts.cu`, with and without the [switch](../../adapters/sparkplug/k06_fused_square.h), in
[tests/k06_reduce_fma](../k06_reduce_fma/README.md).

Two rows show that this line is fused in this build. They show nothing about other lines, compilers or flags.
