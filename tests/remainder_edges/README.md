# remainderf at its edges

`pairs.txt` has 1,395 pairs with a GB10's `remainderf(x, y)`: the words of x and y, the answer with subnormals kept and the one with `-ftz=true`, and a mark. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79)
give the same words. The pairs are

- ties, whose quotient is a whole number and a half, with the numbers beside them: 136 with an even whole number and 117 with an odd one,
- 0, the least and the largest subnormal, 2^-126, 1, 3, the largest number, infinity and two NaNs, each against each with all signs,
- whole multiples of y with the numbers beside them, and
- both sides of |x| = 2^23 |y|, where the method changes, exponents that are 24 to 253 apart, and pairs whose first quotient has to be corrected.

| x, y | Subnormals kept | `-ftz=true` | |
|---|---|---|---|
| 40900000, 40400000 | BFC00000 | BFC00000 | tie, 1.5 threes: to 2, so -1.5 |
| 40F00000, 40400000 | 3FC00000 | 3FC00000 | tie, 2.5 threes: to 2, so 1.5 |
| C0900000, 40400000 | 3FC00000 | 3FC00000 | the sign turns with x |
| 40900000, C0400000 | BFC00000 | BFC00000 | and not with y |
| 00C00000, 00800000 | 80400000 | 80000000 | a tie at 2^-126: the rest is subnormal |
| C0400000, 40400000 | 80000000 | 80000000 | a whole multiple: 0 with the sign of x |
| 00000001, 80000001 | 00000000 | 7FFFFFFF | subnormal numbers |
| 3F800000, 7F800000 | 3F800000 | 3F800000 | infinite y |
| 7F800000, 3F800000 | 7FFFFFFF | 7FFFFFFF | infinite x |
| 3F800000, 80000000 | 7FFFFFFF | 7FFFFFFF | y of 0 |

There is no tie with a quotient of 2^23 or more: x would need more than 24 bits.

The mark is `exact` where both answers are the exact rest, which can be checked without a GPU: 977 pairs, that is each one without a NaN answer. It is `gb10` for the other 418, whose word is the GPU's own.

```sh
python3 -IB tests/remainder_edges/check.py            # this tree
python3 -IB tests/remainder_edges/check.py PREFIX     # the include directory of an installed package
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `remainderf`, `remainder` and `std::remainder`. The controls are the expected words with the last bit turned,
and copies of the header that cut the quotient as `fmodf` does, round each tie up or each down, take the sign of y, or lose the sign of a rest of 0.
