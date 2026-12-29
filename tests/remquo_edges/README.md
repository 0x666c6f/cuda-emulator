# remquof at its edges

`pairs.txt` has 2,074 pairs with a GB10's `remquof(x, y, &quo)`: the words of x and y, then the word of the rest and `quo` with subnormals kept, and the two with `-ftz=true`. `NaN` stands for a NaN rest.
CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give the same in all of them, in both modes. The pairs are

- ties, whose quotient is a whole number and a half, with the numbers beside them: 227 with an even whole number and 195 with an odd one,
- each value of the quotient's low 3 bits, with all signs, for small quotients and for those of 2^23 and more,
- 0, subnormal numbers, 2^-126, 1, 3, the largest number, infinity and two NaNs, each against each with all signs, and
- whole multiples, both sides of |x| = 2^23 |y|, exponents that are 24 to 253 apart, and pairs whose first quotient has to be corrected.

| x, y | Subnormals kept: rest, quo | `-ftz=true` | |
|---|---|---|---|
| 40900000, 40400000 | BFC00000, 2 | BFC00000, 2 | tie, 1.5 threes: to 2 |
| 40F00000, 40400000 | 3FC00000, 2 | 3FC00000, 2 | tie, 2.5 threes: to 2 |
| C0F00000, 40400000 | BFC00000, -2 | BFC00000, -2 | both signs turn with x |
| 40F00000, C0400000 | 3FC00000, -2 | 3FC00000, -2 | that of quo with y |
| 41A80000, 40400000 | 00000000, 7 | 00000000, 7 | 7, the largest quo |
| 41C00000, 40400000 | 00000000, 0 | 00000000, 0 | 8: its low bits are 0 |
| 80000000, 3F800000 | 80000000, 0 | 80000000, 0 | -0 |
| 00C00000, 00800000 | 80400000, 2 | 80000000, 2 | a tie at 2^-126 |
| 00000009, 00000006 | 80000003, 2 | NaN | a tie of subnormal numbers |
| 3F800000, 7F800000 | 3F800000, 0 | 3F800000, 0 | infinite y |
| 3F800000, 00000000 | NaN | NaN | y of 0 |

## What is compared

`crt/math_functions.h` has the same text for both toolkits. The check counts apart

- **specified:** the word of a rest; that the rest is NaN for y of 0, an infinite x and a NaN; and beside a number the sign of `quo` and its low 3 bits. In both modes these are the exact ones, so they can be
  checked without a GPU.
- **the GPU's own:** what the text leaves open. On a GB10 `quo` has no more than the 3 bits, a NaN is 7FFFFFFF, and `quo` is 0 beside it.

```sh
python3 -IB tests/remquo_edges/check.py            # this tree
python3 -IB tests/remquo_edges/check.py PREFIX     # the include directory of an installed package
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `remquof`, `remquo` and `std::remquo`. Each control is a copy of the header with one fault and has to be refused in
its own count alone: a cut quotient, ties up or down, a rest of 0 without its sign, and `quo` without the 1 of rounding up, with the sign of x, with 2 bits, or without the last places of a far quotient; and as
the GPU's own, a `quo` of 1 beside a NaN and one with 6 bits.
