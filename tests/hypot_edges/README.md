# hypotf at its edges

`pairs.txt` has 604 pairs of numbers with a GB10's `hypotf`: their words, the answer with subnormals kept and the one with `-ftz=true`, and a mark. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give the
same words. The pairs are

- 0, the least and the largest subnormal, 2^-126, 1, the largest number, infinity and two NaNs, each against each with all signs,
- the numbers on both sides of the places where the length gets infinite, gets normal, or first shows the smaller number, and
- numbers on both sides of the powers of two at which the scale changes.

| Numbers | Subnormals kept | `-ftz=true` | |
|---|---|---|---|
| 80000000, 80000000 | 00000000 | 00000000 | -0 and -0 |
| 7F800000, 7FC00000 | 7F800000 | 7F800000 | infinity beside a NaN |
| 7F3504F4, 7F3504F1 | 7F7FFFFF | 7F7FFFFF | the last finite length |
| 7F3504F4, 7F3504F2 | 7F800000 | 7F800000 | the next one is infinite |
| 007FFFFF, 000009CC | 007FFFFF | 00000000 | the last subnormal length |
| 007FFFFF, 000009CD | 00800000 | 00000000 | the next one is 2^-126 |
| 3F800000, 39DDB3D6 | 3F800000 | 3F800000 | the smaller number does not show |
| 3F800000, 39DDB3D7 | 3F800001 | 3F800001 | it does |
| 00000001, 7F7FFFFF | 7F7FFFFF | 7F7FFFFF | an extreme ratio |

The mark is `exact` where both answers are the exact length rounded once, or infinite by definition: 452 pairs, which can be checked without a GPU. It is `gb10` for the other 152: 112 with a NaN, whose
word is the GPU's own, and 40 whose answer is not the nearest number, because `hypotf` rounds more than once.

```sh
python3 -IB tests/hypot_edges/check.py            # this tree
python3 -IB tests/hypot_edges/check.py PREFIX     # the include directory of an installed package
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `hypotf`, `hypot` and `std::hypot`. The controls are the expected words with the last bit turned, and copies
of the header that take the scale from the smaller number, do not scale, scale back by half as much, or return NaN for an infinity beside a NaN.
