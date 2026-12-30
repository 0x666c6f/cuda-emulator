# rhypotf at its edges

`rhypotf(x, y)` is 1 / sqrt(x^2 + y^2). It scales the numbers by a power of two that depends on the exponent of the larger one, takes `rsqrt.approx.f32`, and scales the answer.

`pairs.txt` has 1,058 pairs with a GB10's answers: the words of the numbers, the answer with subnormals kept and the one with `-ftz=true`, and a mark. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give the
same words in both modes. The pairs are

- 0, the least and the largest subnormal, 2^-126, 1, the largest number, infinity and two NaNs, each against each with all signs,
- both sides of the places where the answer gets infinite, gets subnormal, or first shows the smaller number, and
- both sides of each power of two at which the scale changes.

| Numbers | Subnormals kept | `-ftz=true` | |
|---|---|---|---|
| 80000000, 00000000 | 7F800000 | 7F800000 | zeros |
| FF800000, 7FC00000 | 00000000 | 00000000 | infinity beside a NaN |
| 00200000, 00000000 | 7F800000 | 7F800000 | 2^-128, the last infinite answer |
| 00200001, 00000000 | 7F7FFFF7 | 7F800000 | the next word |
| 007FFFFF, 00000000 | 7E800001 | 7F800000 | with `-ftz=true` a 0 |
| 00800000, 00000000 | 7E800000 | 7E800000 | and the next word a number |
| 7E800000, 78800000 | 00800000 | 00800000 | the last answer of 2^-126 |
| 7E800000, 78800001 | 007FFFFF | 00000000 | the next one is subnormal |
| 7F7FFFFF, 7F7FFFFF | 0016A09E | 00000000 | the least answer that is not 0 |
| 01FFFFFF, 01FFFFFF | 7CB504F4 | 7CB504F4 | before a change of the scale |
| 02000000, 02000000 | 7CB504F2 | 7CB504F2 | and behind it |

The sample of `several_math_*` ([fast_math](../fast_math/README.md)) has no pair near two of these places. It passes when, with subnormals kept, the place of the infinite answers moves by a word either way,
and in both modes when an answer of 2^-126 is taken for a subnormal one.

The comparison is bit for bit. The mark is `exact` where both answers are the nearest number or given by CUDA's description, 566 pairs, which can be checked without a GPU. It is `gb10` for the other 492:
112 with a NaN, whose word is the GPU's own, and 380 that are up to 2 words from the nearest number, or 0 for 2^-126 with `-ftz=true`.

```sh
python3 -IB tests/rhypot_edges/check.py            # this tree
python3 -IB tests/rhypot_edges/check.py PREFIX     # the include directory of an installed package
```

It needs g++ and the headers alone, and builds as Debug and as Release in both modes. The controls are the expected words with the last bit turned, and copies of the header without the scale of the answer, of
the smaller number or of all, with the infinite answers ending a word early or late, with 2^-126 taken for a subnormal answer, or with NaN for an infinity beside a NaN.
