# modf and frexp of a double

`modf(x, &n)` splits x into a whole number n, x rounded toward zero, and the fraction that is left, both with the sign of x, also where they are 0. `frexp(x, &e)` splits it into a number from 0.5 up to 1, with the
sign of x, and a power of two. Without `device_math.h` they are the C library's. With it they have the steps of CUDA's own functions.

| x | `modf`: fraction, n | `frexp`: number, e | |
|---|---|---|---|
| 8000000000000000 | 8000000000000000, 8000000000000000 | 8000000000000000, 0 | -0 |
| 0000000000000001 | 0000000000000001, 0000000000000000 | 3FE0000000000000, -1073 | the least subnormal number |
| 3FEFFFFFFFFFFFFF | 3FEFFFFFFFFFFFFF, 0000000000000000 | 3FEFFFFFFFFFFFFF, 0 | just below 1 |
| BFF0000000000000 | 8000000000000000, BFF0000000000000 | BFE0000000000000, 1 | -1: the fraction is -0 |
| 3FF8000000000000 | 3FE0000000000000, 3FF0000000000000 | 3FE8000000000000, 1 | 1.5 |
| 432FFFFFFFFFFFFF | 3FE0000000000000, 432FFFFFFFFFFFFE | 3FEFFFFFFFFFFFFF, 52 | 2^52 - 0.5, the last number with a fraction |
| 43E0000000000001 | 0000000000000000, 43E0000000000001 | 3FE0000000000001, 64 | past the range of a `long long` |
| FFF0000000000000 | 8000000000000000, FFF0000000000000 | FFF0000000000000, 0 | -infinity |
| 7FF0000000000001 | 7FF8000000000001, 7FF8000000000001 | 7FF8000000000001, 0 | a signaling NaN gets quiet and keeps its other bits |

`numbers.txt` has 1,146 inputs with a GB10's answers: the word of x, both results of `frexp`, both of `modf`, and a mark. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give the same, each with and without
`-ftz=true`, which has no part in FP64. The inputs, each with both signs, are

- 0, infinity, seven NaNs, 1.5 and the largest number,
- each subnormal power of two, each power from 2^-3 to 2^56 and those around 2^63, and some of the others, with their neighbors on both sides, and
- random numbers between 1/2 and 2^54.

The comparison is bit for bit. The mark is `exact` for the 1,130 numbers, whose results `check.py` also computes from the definitions with whole fractions, and `gb10` for the 16 infinities and NaNs.

```sh
python3 -IB tests/parts_double/check.py            # this tree
python3 -IB tests/parts_double/check.py PREFIX     # the include directory of an installed package
bash tests/parts_double/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both FP32 modes, and asks `modf`, `std::modf`, `frexp` and `std::frexp`. The controls are each of the four expected results with the last bit
turned, and copies of the header with another rule. The one that swaps the outputs of `modf` has to be refused for exactly the inputs whose two results differ, and the one whose exponent is one too large for exactly
the numbers that are not 0. The others round down, go through a `long long`, take 2^51 and above as whole, lose the sign of a zero in either output, give a NaN the fraction 0, or miss the exponent of subnormal numbers.
