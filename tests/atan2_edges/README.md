# atan2f at the edges of the quadrants

`pairs.txt` has 684 pairs with a GB10's `atan2f(y, x)`: the word of y, the word of x, the answer with subnormals kept and the one with `-ftz=true`. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give the
same words. The pairs are

- 0, the least and the largest subnormal, 2^-126, 1 and the largest number with some of their neighbors, infinity and two NaNs, each against each with all signs, and
- the numbers beside which the answer first differs from 0, pi/2 or pi, or is no longer subnormal, on both sides.

| y, x | Subnormals kept | `-ftz=true` |
|---|---|---|
| 0, 0 and -0, 0 | 0 and -0 | the same |
| 0, -0 and -0, -0 | pi and -pi (40490FDB, C0490FDB) | the same |
| infinity, infinity | pi/4 (3F490FDB) | the same |
| infinity, -infinity | 3 pi/4 (4016CBE4) | the same |
| 00000001, 80000001 | 3 pi/4, as of equal numbers | pi, as of zeros |
| 330885AB, -1 | pi | the same |
| 330885AC, -1 | 40490FDA | the same |

The sample of `several_math_*` ([fast_math](../fast_math/README.md)) has such pairs too, but as one digest over 2^20 answers. This names the pair that is wrong.

```sh
python3 -IB tests/atan2_edges/check.py            # this tree
python3 -IB tests/atan2_edges/check.py PREFIX     # the include directory of an installed package
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `atan2f`, `atan2` and `std::atan2`. The controls are the expected words with the last bit turned, and copies
of the header in which x below 0 counts as above, x of -0 as 0, or y of -0 as 0.
