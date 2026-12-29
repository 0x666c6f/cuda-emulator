# The sum inside a tensor instruction, against a GB10

PTX leaves the order and the rounding of the sum in `mma` open. A GB10 (`sm_121a`) has one, and [tensor_sum.h](../../emu/tensor_sum.h)
is it. `ctest` runs these tests in less than a second.

For one element of D = C + Σ a·b, all products of the instruction and C are the addends:

1. Take the largest exponent of the nonzero addends as `top`. For C use its unbiased exponent, at least −126.
   For a product add the two factor exponents and any scale exponents. A product such as 1.5 · 1.5 has exponent 0.
2. Truncate each magnitude to a multiple of 2^(top − 25). For BF16 K=16 and scaled E4M3 K=32 the unit
   has a lower limit of 2^−158.
3. What is left is added exactly, all at once.
4. Truncate the sum toward zero to FP32. For those two shapes a zero magnitude gives +0, even on negative underflow.

Before, the emulator took the exact sum and rounded it once to nearest. That gave other bytes than the GB10 in 9 of 10 rows of
the capture below, by one to a few FP32 steps.

## Where it is measured

A capture from one NVIDIA GB10, with kernels built by nvcc 13.0.88. FP32 words that differ from it:

| Instruction | Words | This rule | Rounded to nearest |
| --- | ---: | ---: | ---: |
| m16n8k32, E4M3 with block scales, C = 0, four sets of selectors | 90,112 | 0 | 38,368 |
| The same in chains of 14, C from the last one | 223,040 | 0 | 201,566 |
| m16n8k16, FP16, in chains of two, for the second stage of an expert layer, from the first stage's output on the GB10 | 104,448 | 0 | 1,461 |

The last row is worked out outside the emulator, in integers from the bytes of the capture. The emulator has all these words too.

## Underflow on GB10

A separate sweep on GB10 (sm_121a, CUDA 13.5) covers 16,384 tiles, including all 509 finite scale sums for
E4M3. Each row below compares the raw FP32 words, including signed zeros. Both the scalar computation and
the full 32-lane call reproduce the capture.

| Shape | Words | Previous mismatches | Of these, sign of zero only | Remaining mismatches |
| --- | ---: | ---: | ---: | ---: |
| Scaled E4M3 K=32 | 2,097,152 | 163,821 | 150,336 | 0 |
| BF16 K=16 | 2,097,152 | 63,222 | 48,650 | 0 |

Run `ctest -R '^mma_gb10_underflow$'` for 15 captured cases per shape. Each uses lane 0's packed operands and
one C register from the indicated tile. Broadcasting that register tests all 128 output positions.

- Tiles 106 and 107 give +0 for −2^−150 and the smallest negative FP32 subnormal for −2^−149.
- Tile 225 subtracts 2^−159 from 2^−147. The smaller term disappears and the output word is `00000004`.
  In tile 226 the subtraction of 2^−158 survives alignment and the result becomes `00000003`.
  Tiles 417 and 418 reverse the signs.
- In tiles 2152 and 2153 a nonzero subnormal C sets the unit to 2^−151. Subtracting 2^−152 from
  2^−149 leaves word `00000001`. Subtracting 2^−151 gives +0 after the final truncation.

These results cover the captured inputs on this device. They do not establish all exceptional-value behavior
or a rule for other shapes. FP16 keeps its previous behavior. MXFP4 uses its own accumulation modes.

## The parts of the test

| Part | What it holds |
| --- | --- |
| `device` | 1,160 words of the capture in `gb10.txt`: eight E4M3 instructions with 128 words each, one 16 × 8 block at the end of a chain of 14, and eight outputs of the expert layer through 256 FP16 instructions each. The emulator must have them all. So must the rule written again in FP64. Five other sums must each miss some in every group: the exact sum rounded or cut off, and the rule with rounding, with 24 and with 26 bits |
| `rule` | Thirteen sums by hand for the steps above, in FP16, BF16 and E4M3, at all 128 places and with the products at four sets of K |
| `places` | Sums of small integers, exact in any order: an element, a scale or a selector in a wrong place shows |
| `kept` | Existing exceptional and boundary behavior |
| `underflow` | Compare an independent FP64 calculation, the scalar sum and every warp output against the captured words |

`gb10.txt` holds the operands and results as the GB10 had them, as big-endian hexadecimal words, or bytes in memory order for `a`, `b`, `codes` and the
scales. The eight outputs of the expert layer are picked: each of the five other sums is wrong for some of them. The other parts are the first ones of their calls.
