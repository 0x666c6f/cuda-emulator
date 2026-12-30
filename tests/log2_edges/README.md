# log2f at powers of two and beside them

`log2f(x)` has a whole number as its answer at each power of two, and at subnormal ones too: the header takes a subnormal x times 2^23 and 23 off the exponent. The next binade begins at the word 3F3504F3 in the
place of 1, near sqrt(1/2), so that numbers on both sides of 1 have the exponent 0. With `-ftz=true` a subnormal x of either sign is 0, and the answer is -infinity.

`numbers.txt` has 501 inputs with a GB10's answers: the word of x, the answer with subnormals kept, the one with `-ftz=true`, and a mark. They are

- the 23 subnormal powers of two, 2^-149 to 2^-127, with two numbers on each side,
- 2^-126, the least normal number, and 2^-127 with eight numbers on each side,
- 29 normal powers of two, from 2^-126 to 2^127, with two numbers on each side,
- the place where the next binade begins in each of these, with a number on each side, and in seven subnormal ones,
- 40 numbers on each side of 1, and 14 more on each side that go further away, and
- zeros, negative numbers, infinities and NaNs.

| x | Subnormals kept | `-ftz=true` | |
|---|---|---|---|
| 00000001 | C3150000 | FF800000 | 2^-149, the least subnormal number: -149 |
| 00400000 | C2FE0000 | FF800000 | 2^-127: -127 |
| 007FFFFF | C2FC0000 | FF800000 | the greatest subnormal number: -126 after rounding |
| 00800000 | C2FC0000 | C2FC0000 | 2^-126: -126 |
| 3F7FFFFF | B3B8AA3B | B3B8AA3B | just below 1 |
| 3F800000 | 00000000 | 00000000 | 1: +0 |
| 3FB504F3 | 3F000000 | 3F000000 | sqrt(2) |
| 80000001 | 7FFFFFFF | FF800000 | a negative subnormal number: a NaN, or that of -0 |

The answers are a GB10's: `tests/fast_math/golden.txt` has digests of its `log2f` for all 2^32 inputs in both modes. The emulator gives both for all inputs, and this table is out of these. The digests are of CUDA
13.0 (V13.0.88); 13.5 (V13.5.79) gave the same answers for all inputs. The regular test compares 2^20 inputs, with 3 of the 23 subnormal powers of two, and passes with -126 for 2^-127, with 0 for the numbers
that are 5 to 63 places from 1, or with a next binade that begins one word later.

The mark is `exact` where both answers are log2(x) rounded once: 478 inputs, which can be checked without a GPU. It is `gb10` for the other 23: five NaNs, and 18 numbers whose answer is the one beside it.

```sh
python3 -IB tests/log2_edges/check.py            # this tree
python3 -IB tests/log2_edges/check.py PREFIX     # the include directory of an installed package
bash tests/log2_edges/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `log2f`, `log2` and `std::log2`. The controls are the expected words with the last bit turned, and copies of the header
that give -126 for 2^-127, an exponent one too large for each subnormal number, -127 for 2^-126, whole numbers beside the powers of two, 0 close to 1, a next binade one word later, or the subnormal numbers of the
other mode. Each has to be refused for exactly the inputs that it changes.
