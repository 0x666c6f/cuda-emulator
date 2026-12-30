# fmaxf and fminf at their edges

`fmaxf(x, y)` is the larger of two numbers and `fminf(x, y)` the smaller. One NaN gives the other number, a signaling NaN too. -0 lies below 0. Two NaNs give the GPU's own NaN, 7FFFFFFF.

`pairs.txt` has 1,740 pairs with a GB10's answers: the words of x and y, `fmaxf` with subnormals kept and with `-ftz=true`, `fminf` in the same two modes, and a mark. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79)
give the same words in both modes. The pairs are

- 0, subnormal numbers, 2^-126, 1, the largest number, some of their neighbors, infinity and five NaNs, two of them signaling, each against each with all signs, and
- neighbors on both sides of powers of two, in both orders and with all signs.

| x, y | `fmaxf` | with `-ftz=true` | `fminf` | with `-ftz=true` | |
|---|---|---|---|---|---|
| 80000000, 00000000 | 00000000 | 00000000 | 80000000 | 80000000 | -0 lies below 0 |
| 80000001, 80000000 | 80000000 | 80000000 | 80000001 | 80000000 | a subnormal number and -0 |
| 00000001, 80000001 | 00000001 | 00000000 | 80000001 | 80000000 | flushed, they are 0 and -0 |
| 007FFFFF, 00800000 | 00800000 | 00800000 | 007FFFFF | 00000000 | both sides of 2^-126 |
| 7F800001, 80000000 | 80000000 | 80000000 | 80000000 | 80000000 | a signaling NaN; C's `fmaxf` may give a NaN |
| FF800000, 7FC00000 | FF800000 | FF800000 | FF800000 | FF800000 | a quiet NaN |
| 7F800001, FFC12345 | 7FFFFFFF | 7FFFFFFF | 7FFFFFFF | 7FFFFFFF | two NaNs |

The comparison is bit for bit. The mark is `exact` for the 1,640 pairs with at most one NaN: their answers follow from the rule, so they can be checked without a GPU. It is `gb10` for the 100 pairs of two NaNs.

```sh
python3 -IB tests/fmax_edges/check.py            # this tree
python3 -IB tests/fmax_edges/check.py PREFIX     # the include directory of an installed package
bash tests/fmax_edges/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `fmaxf`, `fmax` and `std::fmax`, and the same three for the smaller number. The controls are the expected words with
the last bit turned, and copies of the header with another rule. The two that select the other number have to be refused for exactly the pairs of two unlike numbers. The others give y for two zeros, compare
plainly and so lose x beside a NaN, let a signaling NaN win, give y for two NaNs, or flush in the wrong mode.
