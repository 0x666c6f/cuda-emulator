# rnorm4df at its edges

`rnorm4df(a, b, c, d)` is 1 / sqrt(a^2 + b^2 + c^2 + d^2). It scales the numbers by a power of two that depends on the exponent of the largest one, adds the squares in an order that depends on their sizes and
their places, takes `rsqrt.approx.f32`, and scales the answer.

`vectors.txt` has 4,766 vectors with a GB10's answers: the words of the four numbers, the answer with subnormals kept and the one with `-ftz=true`, and a mark. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give
the same words in both modes. The vectors are

- 0, the least subnormal, 2^-126, 1, the largest number, infinity and a NaN in each of the four places, all 2,401 of them, the signs in turn, and zeros with all signs,
- both sides of the places where the answer gets finite, gets subnormal, or first shows the fourth number, in every order on the one side and with each number in each place on the other,
- mixed magnitudes, up to 2^24 apart, in every order, with squares that are out of range without a scale, and
- both sides of powers of two at which the scale changes.

| Numbers | Subnormals kept | `-ftz=true` | |
|---|---|---|---|
| 00000000, 00000000, 00000000, 00000000 | 7F800000 | 7F800000 | zeros |
| 7FC00000, FF800000, 80000000, BF800000 | 00000000 | 00000000 | infinity beside a NaN |
| 80000000, 7FC00000, BF800000, 80000000 | 7FFFFFFF | 7FFFFFFF | a NaN |
| 80100000, 80100000, 00100000, 00100000 | 7F800000 | 7F800000 | a length of 2^-128, the last infinite answer |
| 80200001, 80000000, 00000000, 00000000 | 7F7FFFF7 | 7F800000 | the next word |
| 00800000, 80000000, 00000000, 00000000 | 7E800000 | 7E800000 | the least number that is not 0 with `-ftz=true` |
| FE000000, FE000000, FE000000, FE000000 | 00800000 | 00800000 | a length of 2^126: the answer 2^-126 |
| FE800001, 80000000, 00000000, 80000000 | 007FFFFE | 00000000 | beyond it: subnormal |
| 3F800000, FF7FFFFF, 80000001, 80800000 | 00200000 | 00000000 | mixed magnitudes |
| 7F7FFFFF, 7F7FFFFF, 7F7FFFFF, 7F7FFFFF | 00100000 | 00000000 | the least answer that is not 0 |

The sample of `several_math_*` ([fast_math](../fast_math/README.md)) does not come near two of these places. In units of the last place its nearest lengths are about 13,700 below and 130,000 above 2^-128, and
354 below and 121 above 2^126. Faults in a copy of the header:

| Fault | Regular test | `rnorm4d_edges` |
|---|---|---|
| kept, infinite one word less or more | passes | fails |
| kept or `-ftz=true`, 2^-126 as a subnormal answer | passes | fails |
| `-ftz=true`, infinite one word more | fails | fails |
| no scale | fails | fails |

The comparison is bit for bit. The mark is `exact` where both answers are the nearest number, or given by CUDA's description: 3,028 vectors, which can be checked without a GPU. It is `gb10` for the other 1,738:
675 with a NaN, whose word is the GPU's own, and 1,063 that are up to 2 words from the nearest number, or 0 for 2^-126 with `-ftz=true`.

```sh
python3 -IB tests/rnorm4d_edges/check.py            # this tree
python3 -IB tests/rnorm4d_edges/check.py PREFIX     # the include directory of an installed package
bash tests/rnorm4d_edges/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, and builds as Debug and as Release in both modes. The controls are the expected words with the last bit turned, and copies of the header without any scale, without that of the
answer or of one number, without one number, with the infinite answers ending a word early or late, with 2^-126 taken for a subnormal answer, or with NaN for an infinity beside a NaN.
