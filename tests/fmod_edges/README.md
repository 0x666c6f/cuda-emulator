# fmodf at its edges

`pairs.txt` has 888 pairs with a GB10's `fmodf(x, y)`: the words of x and y, the answer with subnormals kept and the one with `-ftz=true`, and a mark. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give the
same words. The pairs are

- 0, the least and the largest subnormal, 2^-126, 1, 3, the largest number, infinity and two NaNs, each against each with all signs,
- whole multiples of y with the numbers beside them, and halves,
- both sides of |x| = 2^23 |y|, where the method changes, and exponents that are 24 to 253 apart, and
- pairs whose first quotient is too large by 1, or too small by 1, 2 or 3. The last two need |y| from 2^126 on, where the first quotient is 0.

| x, y | Subnormals kept | `-ftz=true` | |
|---|---|---|---|
| 80000000, 3F800000 | 80000000 | 80000000 | -0 keeps its sign |
| C0400000, 40400000 | 80000000 | 80000000 | a whole multiple: 0 with the sign of x |
| 40900000, 40400000 | 3FC00000 | 3FC00000 | half way: 1.5, not -1.5 |
| 00000001, 80000001 | 00000000 | 7FFFFFFF | subnormal numbers |
| 7F7FFFFF, 00000003 | 00000000 | 7FFFFFFF | the farthest exponents |
| 3F800000, 7F800000 | 3F800000 | 3F800000 | infinite y |
| 7F800000, 3F800000 | 7FFFFFFF | 7FFFFFFF | infinite x |
| 3F800000, 80000000 | 7FFFFFFF | 7FFFFFFF | y of 0 |
| 7F7FFFFF, 7ED12AA0 | 7E3B557C | 7E3B557C | y above 2^126 |

The mark is `exact` where both answers are the exact rest, which can be checked without a GPU: 570 pairs, that is each one without a NaN answer. It is `gb10` for the other 318, whose word is the GPU's own.

```sh
python3 -IB tests/fmod_edges/check.py            # this tree
python3 -IB tests/fmod_edges/check.py PREFIX     # the include directory of an installed package
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `fmodf`, `fmod` and `std::fmod`. The controls are the expected words with the last bit turned, and copies
of the header that take the sign of y, lose the sign of a rest of 0, round the quotient to the nearest number, or leave out the last step of a quotient of 2^23 and more.
