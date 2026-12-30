# exp2f at whole numbers and beside them

`exp2f(n)` is exactly 2^n for a whole number n. Just below n the answer comes from the end of the unit's table and the exponent n - 1, so that both change at n, and for a negative n the fraction is turned round.

`numbers.txt` has 1,262 inputs with a GB10's answers: the word of x, the answer, which is the same with subnormals kept and with `-ftz=true`, and a mark. They are 0 and -0, and each whole number from -125 to 127
with two inputs on each side. The results from -126 down are subnormal or next to it, and are not part of this.

| x | Answer | |
|---|---|---|
| 403FFFFF | 40FFFFFE | just below 3 |
| 40400000 | 41000000 | 3: 8 |
| 40400001 | 41000002 | just above it |
| C2C5FFFF | 0E00002C | just above -99 |
| C2C60000 | 0E000000 | -99: 2^-99 |
| C2C60001 | 0DFFFFA6 | just below it |
| 42FE0000 | 7F000000 | 127: 2^127 |

The answers are a GB10's: `tests/fast_math/golden.txt` has digests of its `exp2f` for all 2^32 inputs in both modes. The emulator gives both for all inputs, and this table is out of these. The digests are of CUDA
13.0 (V13.0.88). The regular test compares 2^20 inputs. Of the 252 whole numbers other than 0 it has the 14 that are a power of two or its negative, and passes with a wrong answer for all the others.

The mark is `exact` where the answer is 2^x rounded once: 668 inputs, the whole numbers among them, which can be checked without a GPU. It is `gb10` for the other 594, where the answer is one place beside it.

```sh
python3 -IB tests/exp2_integers/check.py            # this tree
python3 -IB tests/exp2_integers/check.py PREFIX     # the include directory of an installed package
bash tests/exp2_integers/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `exp2f`, `exp2` and `std::exp2`. The controls are the expected words with the last bit turned, and copies of the header
that are one place down at whole numbers, give twice the answer just below one, 2^n beside n, or 2^x rounded once. Each has to be refused for exactly the inputs that it changes.
