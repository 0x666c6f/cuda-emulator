# norm3df at its edges

`norm3df(a, b, c)` is sqrt(a^2 + b^2 + c^2). It scales the numbers by a power of two that depends on the exponent of the largest one, and adds the squares in an order that depends on their sizes.

`triples.txt` has 2,766 triples with a GB10's answers: the words of the numbers, the answer with subnormals kept and the one with `-ftz=true`, and a mark. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give the
same words in both modes. The triples are

- 0, the least and the largest subnormal, 2^-126, 1, the largest number, infinity and a NaN, each with each and with each, the signs in turn, and zeros with all signs,
- both sides of the places where the length gets infinite, gets normal, or first shows the third number, in every order of the numbers,
- mixed magnitudes, up to 2^64 apart, in every order, with squares that are out of range without a scale, and
- both sides of powers of two at which the scale changes.

| Numbers | Subnormals kept | `-ftz=true` | |
|---|---|---|---|
| 80000000, 00000000, 80000000 | 00000000 | 00000000 | zeros |
| 7F800000, 7FC00000, 00000000 | 7F800000 | 7F800000 | infinity beside a NaN |
| 3F800000, 7FC00000, 00000000 | 7FFFFFFF | 7FFFFFFF | a NaN |
| FF7FFFFF, 7F7FFFFF, FF7FFFFF | 7F800000 | 7F800000 | too long |
| FF7FFFFF, 3F800000, 00000001 | 7F7FFFFF | 7F7FFFFF | mixed magnitudes |
| 80000001, 00000001, 00000001 | 00000002 | 00000000 | the least subnormal numbers |
| 80000001, 80000002, 80000002 | 00000003 | 00000000 | 3 times the least |
| 00800000, 007FFFFF, 00000000 | 00B504F2 | 00800000 | one number counts as 0 with `-ftz=true` |

The comparison is bit for bit. The mark is `exact` where both answers are the exact length rounded once, or given by CUDA's description: 1,951 triples, which can be checked without a GPU. It is `gb10` for the
other 815: 128 with a NaN, whose word is the GPU's own, and 687 where rounding more than once gives a neighbor of the nearest number.

```sh
python3 -IB tests/norm3d_edges/check.py            # this tree
python3 -IB tests/norm3d_edges/check.py PREFIX     # the include directory of an installed package
```

It needs g++ and the headers alone, and builds as Debug and as Release in both modes. The controls are the expected words with the last bit turned, and copies of the header that add the squares without a scale,
so that they overflow and underflow, lose the scale of the middle number, take `hypotf` of `hypotf`, get infinite one word early, take 2^-126 for a subnormal answer, or give NaN for an infinity beside a NaN.
