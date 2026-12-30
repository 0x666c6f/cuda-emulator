# norm4df at its edges

`norm4df(a, b, c, d)` is sqrt(a^2 + b^2 + c^2 + d^2). It scales the numbers by a power of two that depends on the exponent of the largest one, and adds the squares in an order that depends on their sizes and
their places.

`vectors.txt` has 4,557 vectors with a GB10's answers: the words of the four numbers, the answer with subnormals kept and the one with `-ftz=true`, and a mark. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give
the same words in both modes. The vectors are

- 0, the least subnormal, 2^-126, 1, the largest number, infinity and a NaN in each of the four places, all 2,401 of them, the signs in turn, and zeros with all signs,
- both sides of the places where the length gets infinite, gets normal, or first shows the fourth number, in every order on the one side and with each number in each place on the other,
- mixed magnitudes, up to 2^24 apart, in every order, with squares that are out of range without a scale, and
- both sides of powers of two at which the scale changes.

| Numbers | Subnormals kept | `-ftz=true` | |
|---|---|---|---|
| 00000000, 00000000, 00000000, 00000000 | 00000000 | 00000000 | zeros |
| 7FC00000, FF800000, 80000000, BF800000 | 7F800000 | 7F800000 | infinity beside a NaN |
| 80000000, 7FC00000, BF800000, 80000000 | 7FFFFFFF | 7FFFFFFF | a NaN |
| 3F800000, FF7FFFFF, 80000001, 80800000 | 7F7FFFFF | 7F7FFFFF | mixed magnitudes |
| 00000001, 00000001, 00000001, 00000001 | 00000002 | 00000000 | twice the least subnormal number |
| 80800000, 007FFFFF, 00000000, 80000001 | 00B504F2 | 00800000 | three of them count as 0 with `-ftz=true` |

The comparison is bit for bit. The mark is `exact` where both answers are the exact length rounded once, or given by CUDA's description: 3,348 vectors, which can be checked without a GPU. It is `gb10` for the
other 1,209: 675 with a NaN, whose word is the GPU's own, and 534 where rounding more than once gives a neighbor of the nearest number.

```sh
python3 -IB tests/norm4d_edges/check.py            # this tree
python3 -IB tests/norm4d_edges/check.py PREFIX     # the include directory of an installed package
```

It needs g++ and the headers alone, and builds as Debug and as Release in both modes. The controls are the expected words with the last bit turned, and copies of the header that add the squares without a scale,
so that they overflow and underflow, lose the scale of one number, drop one, take `hypotf` of two `hypotf`, get infinite one word early, take 2^-126 for a subnormal answer, or give NaN for an infinity beside
a NaN.
