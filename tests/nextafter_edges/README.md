# nextafterf at its edges

`nextafterf(x, y)` is the next number from x toward y, y itself for equal numbers, and a NaN for a NaN. With `-ftz=true` there are no subnormal numbers: they count as 0, and 2^-126 is next to 0.

`pairs.txt` has 2,304 pairs with a GB10's answers: the words of x and y, the answer with subnormals kept and the one with `-ftz=true`, and a mark. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give the same
words in both modes. The pairs are

- 0, the ends of the subnormal numbers, 2^-126, 1, the largest number, their neighbors, infinity and two NaNs, each against each with all signs, and
- 37 powers of two and the numbers before them, toward 0, a neighbor on each side, themselves and infinity, with all signs.

| x, y | Subnormals kept | `-ftz=true` | |
|---|---|---|---|
| 80000000, 00000000 | 00000000 | 00000000 | equal zeros: y |
| 00000000, 80000000 | 80000000 | 80000000 | the same |
| 00000000, BF800000 | 80000001 | 80800000 | from 0 to the least number, with the sign of y |
| 80000001, 3F800000 | 80000000 | 00800000 | to 0, with the sign of x; with `-ftz=true` x is 0 already |
| 007FFFFF, 3F800000 | 00800000 | 00800000 | from the largest subnormal number; with `-ftz=true` it is 0 |
| 00800000, 00000000 | 007FFFFF | 00000000 | down from 2^-126 |
| 7F7FFFFF, 7F800000 | 7F800000 | 7F800000 | from the largest number to infinity |
| 7F800000, 00000000 | 7F7FFFFF | 7F7FFFFF | and back |
| FF800000, FF800000 | FF800000 | FF800000 | equal infinities |
| 3F800000, 7FC00000 | 7FFFFFFF | 7FFFFFFF | a NaN |

The comparison is bit for bit. The mark is `exact` for the 2,080 pairs without a NaN: both answers follow from the definition, so they can be checked without a GPU. It is `gb10` for the other 224, whose NaN
has the GPU's own word.

```sh
python3 -IB tests/nextafter_edges/check.py            # this tree
python3 -IB tests/nextafter_edges/check.py PREFIX     # the include directory of an installed package
bash tests/nextafter_edges/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `nextafterf`, `nextafter` and `std::nextafter`. The controls are the expected words with the last bit turned, and
copies of the header that step away from y, by two words, not at all, or never to infinity, give x for two zeros, or take the other mode's least number after 0.
