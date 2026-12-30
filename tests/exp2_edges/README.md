# exp2f where its results are subnormal

`exp2f(x)` is 2^x. Below x = -126 its results are subnormal: the GPU takes 2^(x / 2) from its approximate unit and squares it, and the square is rounded to the places that are left, a tie to the even number. The
last result that is not 0 is that of the number just above -150. With `-ftz=true` each result below 2^-126 is 0.

`numbers.txt` has 492 inputs with a GB10's answers: the word of x, the answer with subnormals kept, the one with `-ftz=true`, and a mark. They are

- each x from -150.5 to -126 whose square is a tie, with a number on each side,
- both sides of each step of the last results: 0, 1, 2 and so on up to 2^-146,
- the whole numbers from -125 to -152 with their neighbors, 90 numbers just below -126, and
- 0, 1, numbers far below and at the upper end, infinities and NaNs.

| x | Subnormals kept | `-ftz=true` | |
|---|---|---|---|
| C2FC0000 | 00800000 | 00800000 | -126: 2^-126 |
| C2FC0001 | 007FFFD3 | 00000000 | just below it: subnormal |
| C314FFFF | 00000001 | 00000000 | just above -149 |
| C3150000 | 00000001 | 00000000 | -149: the least subnormal number |
| C315FFFF | 00000001 | 00000000 | just above -150: still the least number |
| C3160000 | 00000000 | 00000000 | -150: a tie, to 0 |
| C3160001 | 00000000 | 00000000 | and 0 from there on |
| FF800000 | 00000000 | 00000000 | -infinity |

For 420 of the 492 inputs the answer is a subnormal number, and 0 with `-ftz=true`. For the others both modes give the same.

The answers are a GB10's: `tests/fast_math/golden.txt` has digests of its `exp2f` for all 2^32 inputs in both modes. The emulator gives both for all inputs, and this table is out of these. The digests are of CUDA
13.0 (V13.0.88); 13.5 (V13.5.79) gave the same answers for all inputs. The regular test compares 2^20 inputs, each 4,097th word there, and passes with another answer for -150, for -126, or for each tie.

The mark is `exact` where both answers are 2^x rounded once: 333 inputs, which can be checked without a GPU. It is `gb10` for the other 159, whose last places come from the unit, and for NaNs.

```sh
python3 -IB tests/exp2_edges/check.py            # this tree
python3 -IB tests/exp2_edges/check.py PREFIX     # the include directory of an installed package
bash tests/exp2_edges/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `exp2f`, `exp2` and `std::exp2`. The controls are the expected words with the last bit turned, and copies of the header
that give the least number for -150, 0 from -149 down, 0 for each subnormal result, 0 for -126, or subnormal results with `-ftz=true` too: these have to be refused for exactly the inputs that they change. Others
round ties up, cut, or scale by 2^24 in the place of the square.
