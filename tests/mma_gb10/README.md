# The sum inside a tensor instruction, against a GB10

PTX leaves the order and the rounding of the sum in `mma` open. A GB10 (`sm_121a`) has one, and [tensor_sum.h](../../emu/tensor_sum.h)
is it. `ctest` runs these tests without a Sparkplug checkout, in less than a second.

For one element of D = C + Σ a·b, all products of the instruction and C are the addends:

1. The exponent of an addend: of C, its exponent field without the bias; of a product, the sum of the two factors' and of
   their scales'. A product is not normalized first, so 1.5 · 1.5 has exponent 0. `top` is the largest.
2. Each magnitude is cut off below 2^(top − 25), not rounded.
3. What is left is added exactly, all at once.
4. The sum is cut off to 24 bits, toward zero.

Before, the emulator took the exact sum and rounded it once to nearest. That gave other bytes than the GB10 in 9 of 10 rows of
the batch HB3-MMA of IH-337, by one to a few FP32 steps.

## Where it is measured

The sealed capture of HB3-MMA: Sparkplug `daa208b9`, nvcc 13.0.88, one NVIDIA GB10. FP32 words that differ from the capture:

| Instruction | Words | This rule | Rounded to nearest |
| --- | ---: | ---: | ---: |
| m16n8k32, E4M3 with block scales, C = 0, four sets of selectors (`check8_mma` of the benchmark) | 90,112 | 0 | 38,368 |
| The same in chains of 14, C from the last one (`y32` of `check8_gemm`) | 223,040 | 0 | 201,566 |
| m16n8k16, FP16, in chains of two (`y` of K08 from the `h` that the GB10 wrote, the slots that have a route) | 104,448 | 0 | 1,461 |

The last row is worked out outside the emulator, in integers from the bytes of the capture. The emulator has all these words too.

## What is not measured

- **BF16.** `emu::mma_gb10::bf16` takes the rule of FP16. Kernels of two other captures have the instruction (HB1 wave 1 and HB2), and
  those captures have the same bytes with the old sum.
- **MXFP4.** `mxf4_emu.h` is as it was. HB3-MMA and HB3-exact have the same bytes with this rule, with one rounding and with an FP32
  addition for each product.
- **Zeros and subnormals.** Whether a product of zero has a part in step 1: the captures match either way. A subnormal
  factor counts with the exponent of the least normal one, and no capture is known to depend on it.
- **NaN, infinity, a sum past FP32 or below 2^-126, the sign of an exact zero.** They stay as the emulator had them, except that −0
  with nothing but −0 to add is now +0.

## The parts of the test

| Part | What it holds |
| --- | --- |
| `device` | 1,160 words of the capture in `gb10.txt`: eight E4M3 instructions with 128 words each, one 16 × 8 block at the end of a chain of 14, and eight outputs of K08 through 256 FP16 instructions each. The emulator must have them all. So must the rule written again in FP64. Five other sums must each miss some in every group: the exact sum rounded or cut off, and the rule with rounding, with 24 and with 26 bits |
| `rule` | Thirteen sums by hand for the steps above, in FP16, BF16 and E4M3, at all 128 places and with the products at four sets of K |
| `places` | Sums of small integers, exact in any order: an element, a scale or a selector in a wrong place shows |
| `kept` | The points above that are not measured, so that a change of them is noticed. No evidence about a device |

[fp16_sum.h](fp16_sum.h) is the rule once more, in integers. The references of [k06_line](../k06_line/README.md),
[k06_batch](../k06_batch/README.md), [k07_ring](../k07_ring/README.md) and [expert_ring_pass](../expert_ring_pass/README.md) use it. None of these runs in `ctest`.

`gb10.txt` holds the operands and results as the GB10 had them, as big-endian hexadecimal words, or bytes in memory order for `a`, `b`, `codes` and the
scales. The eight outputs of K08 are picked: each of the five other sums is wrong for some of them. The other parts are the first ones of their calls.
