# fdimf at its edges

`fdimf(x, y)` is 0 for x <= y and x - y, rounded once, for x > y. A NaN gives a NaN.

`pairs.txt` has 1,242 pairs with a GB10's answers: the words of x and y, the answer with subnormals kept and the one with `-ftz=true`, and a mark. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give the same
words in both modes. The pairs are

- 0, subnormal numbers, 2^-126, 1, the largest number, some of their neighbors, infinity and two NaNs, each against each with all signs,
- equal numbers and neighbors, from subnormal ones to 2^127, in both orders and with both signs,
- differences on both sides of 2^-126, and
- differences that are ties or beside them, and those that round to infinity or just do not.

| x, y | Subnormals kept | `-ftz=true` | |
|---|---|---|---|
| 80000000, 00000000 | 00000000 | 00000000 | -0 and 0 are equal; their difference would be -0 |
| 7F800000, 7F800000 | 00000000 | 00000000 | equal infinities; their difference would be NaN |
| 3F800001, 3F800000 | 34000000 | 34000000 | neighbors: 2^-23 |
| 00800001, 00800000 | 00000001 | 00000000 | neighbors beside 2^-126: a subnormal difference |
| 007FFFFF, 00000001 | 007FFFFE | 00000000 | subnormal numbers |
| 7F7FFFFF, F2FFFFFF | 7F7FFFFF | 7F7FFFFF | just below half a unit |
| 7F7FFFFF, F3000000 | 7F800000 | 7F800000 | half a unit: rounds to infinity |
| FF800000, 7FC00000 | 7FFFFFFF | 7FFFFFFF | a NaN |

The comparison is bit for bit. The mark is `exact` for the 1,034 pairs without a NaN: both answers follow from the rule, so they can be checked without a GPU. It is `gb10` for the other 208, whose NaN has the
GPU's own word.

```sh
python3 -IB tests/fdim_edges/check.py            # this tree
python3 -IB tests/fdim_edges/check.py PREFIX     # the include directory of an installed package
bash tests/fdim_edges/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `fdimf`, `fdim` and `std::fdim`. The controls are the expected words with the last bit turned, and copies of the
header that subtract plainly, take the absolute difference, give 0 for x < y alone, give 0 beside a NaN, or take subnormal differences for 0.
