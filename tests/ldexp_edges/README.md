# ldexpf, scalbnf and scalblnf at their edges

All three give x * 2^n, rounded once to the nearest number, a tie to the even one. `ldexpf` and `scalbnf` take n as an `int`, `scalblnf` as a `long`, and past the range of an `int` it still counts in full.
Zeros and infinities stay as they are, and a NaN gives the GPU's own NaN. With `-ftz=true` a subnormal x is 0, and so is a result that is below 2^-126 before it is rounded.

`pairs.txt` has 2,560 pairs with a GB10's answers: the word of x, n, the answers with subnormals kept and with `-ftz=true`, and a mark. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give the same words, and the three
functions agree wherever n is an `int`. The pairs are 16 values of x with both signs, zeros, subnormal numbers, 2^-126, 1 and its neighbors, 1.5, the largest number, infinity and two NaNs, each with 80 values of n:

- 0 and both signs of 1, 2, 22 to 25 and 100 to 103, where the method changes,
- 125 to 129, 148 to 152, 252 to 256 and 275 to 279, the ends of the range for some x, and
- 65536, the ends of an `int`, 2^32 with its neighbors, 2^40 and the ends of a `long`.

| x, n | Subnormals kept | `-ftz=true` | |
|---|---|---|---|
| 80000000, 65536 | 80000000 | 80000000 | -0 |
| 80000001, 276 | FF000000 | 80000000 | from the least subnormal number to -2^127 |
| 80000001, 277 | FF800000 | 80000000 | and past the range |
| 3F800000, -149 | 00000001 | 00000000 | the least subnormal number |
| 3F800000, -150 | 00000000 | 00000000 | a tie, to 0 |
| 3F800001, -150 | 00000001 | 00000000 | just above it |
| 3FFFFFFF, -127 | 00800000 | 00000000 | rounds to 2^-126; flushed, since it is below before |
| 7F7FFFFF, 1 | 7F800000 | 7F800000 | overflow |
| 7F7FFFFF, -277 | 00000001 | 00000000 | from the largest number to the least |
| 3F800000, -2147483648 | 00000000 | 00000000 | the least `int` |
| 3F800000, 4294967296 | 7F800000 | 7F800000 | 2^32: cut to an `int` it would be 0, and the answer 1 |
| 7F800001, 1 | 7FFFFFFF | 7FFFFFFF | a NaN |

The comparison is bit for bit. The mark is `exact` for the 2,240 pairs without a NaN, whose answers `check.py` also computes from the definition, and `gb10` for the other 320.

```sh
python3 -IB tests/ldexp_edges/check.py            # this tree
python3 -IB tests/ldexp_edges/check.py PREFIX     # the include directory of an installed package
bash tests/ldexp_edges/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks the three functions, their overloads without the f and those of `std`. The controls are the expected words with the last
bit turned, and copies of the header with another rule. The one whose exponent is one too large has to be refused for exactly the answers that this changes by the definition. The others hold n to a smaller range,
give x for the least `int`, cut a `long` to an `int`, overflow at the largest number, cut subnormal results, or treat subnormal numbers as in the other mode.
