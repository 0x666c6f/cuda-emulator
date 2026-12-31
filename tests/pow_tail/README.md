# powf where its answers become 0

`powf(x, y)` works out n = y * log2(|x|) in two parts, a rounded one and what is left, and then 2^n. An answer down to 2^-149 is subnormal, and one above 2^-150 still rounds up to 2^-149. The header gives 0
at once for a rounded n below -152, where that is the answer anyway. For a cut at -150 it would not be: the rounded n can be -150 for an answer that lies above 2^-150. With `-ftz=true` each answer below
2^-126 is 0.

`pairs.txt` has 236 pairs with a GB10's answers: the words of x and y, the answer with subnormals kept, the one with `-ftz=true`, and a mark. They are

- 189 pairs with n within 0.0002 of -150, on both sides, 87 of them with an answer of 2^-149 or -2^-149, and
- 47 pairs with n within 0.00006 of -126, on both sides.

| x, y | Subnormals kept | `-ftz=true` | |
|---|---|---|---|
| 5FFD2381, C013BAAA | 00000001 | 00000000 | the rounded n is -150, the exact one -149.999994 |
| 57B384E3, C045FCB6 | 00000001 | 00000000 | the same with -149.999996 |
| 53FB3775, C06A4D4C | 00000000 | 00000000 | n is -150.00006 |

The answers are a GB10's: `tests/fast_math/golden.txt` has digests of its `powf` for 2^32 pairs in both modes. The emulator gives both, and this table is out of these. Among all of them only the first two pairs
above notice a cut that begins at -150. The digests are of CUDA 13.0 (V13.0.88); 13.5 (V13.5.79) gave the same answers.

The mark is `exact` or `last` where both answers are x^y rounded once: 233 pairs, which can be checked without a GPU. It is `last` for the two pairs whose rounded n is -150, and `gb10` for the other 3.

The regular test compares 2^20 of the pairs. The last of them with an answer above 0 has n = -149.998, so that it passes with 0 from 2^-149.999 on. `tests/pow_edges` has no pair near.

```sh
python3 -IB tests/pow_tail/check.py            # this tree
python3 -IB tests/pow_tail/check.py PREFIX     # the include directory of an installed package
bash tests/pow_tail/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `powf`, `pow` and `std::pow`. The controls are the expected words with the last bit turned, and copies of the header
that give 0 from 2^-150, 2^-149.999 or 2^-125.999 on. The copies have to be refused for exactly the pairs that they change.
