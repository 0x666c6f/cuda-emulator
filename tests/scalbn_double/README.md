# scalbn, ldexp and scalbln of a double

All three give x * 2^n, rounded once to the nearest number, a tie to the even one. `scalbn` and `ldexp` take n as an `int`, `scalbln` as a `long`, and past the range of an `int` it still counts in full.
Without `device_math.h` they are the C library's. With it they are the sequence of CUDA's own functions: one factor, or four for a far exponent.

| x, n | Answer | |
|---|---|---|
| 8000000000000000, 65536 | 8000000000000000 | -0 |
| 8000000000000001, 2097 | FFE0000000000000 | from the least subnormal number to -2^1023 |
| 8000000000000001, 2098 | FFF0000000000000 | and past the range |
| 3FF0000000000000, -1074 | 0000000000000001 | the least subnormal number |
| 3FF0000000000000, -1075 | 0000000000000000 | a tie, to 0 |
| 3FF0000000000001, -1075 | 0000000000000001 | just above it |
| 3FFFFFFFFFFFFFFF, -1023 | 0010000000000000 | rounds to 2^-1022 |
| 7FEFFFFFFFFFFFFF, 1 | 7FF0000000000000 | overflow |
| 7FEFFFFFFFFFFFFF, -2098 | 0000000000000001 | from the largest number to the least |
| 3FF0000000000000, -2147483648 | 0000000000000000 | the least `int` |
| 3FF0000000000000, 4294967296 | 7FF0000000000000 | 2^32: cut to an `int` it would be 0, and the answer 1 |
| 7FF0000000000001, 1 | 7FF8000000000001 | a signaling NaN gets quiet and keeps its other bits |

`pairs.txt` has 2,944 pairs with a GB10's answers: the word of x, n, the answer and a mark. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give the same words, each with and without `-ftz=true`, which has no part in
FP64, and the three functions agree wherever n is an `int`. The pairs are 16 values of x with both signs, zeros, subnormal numbers, 2^-1022, 1 and its neighbors, 1.5, the largest number, infinity and two NaNs,
each with 92 values of n: around 0, 52, 512, 970, 1023, 1074, 2046, 2098 and 2201, the ends of an `int`, 2^32 with its neighbors, 2^40 and the ends of a `long`, with both signs.

The comparison is bit for bit. The mark is `exact` for the 2,576 pairs without a NaN, whose answers `check.py` also computes from the definition with whole fractions, and `gb10` for the other 368.

```sh
python3 -IB tests/scalbn_double/check.py            # this tree
python3 -IB tests/scalbn_double/check.py PREFIX     # the include directory of an installed package
bash tests/scalbn_double/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both FP32 modes, and asks the three functions and those of `std`. The controls are the expected words with the last bit turned, and copies of
the header with another rule. The one whose exponent is one too large has to be refused for exactly the answers that this changes by the definition. The others hold n to a smaller range, give x for the least
`int`, cut a `long` to an `int`, overflow at the largest number, lose the subnormal results of far exponents, give the least number where a result gets 0, or keep a signaling NaN.
