# nextafter, copysign, fdim, fmax and fmin of a double

- `nextafter(x, y)` is the neighbor of x in the direction of y, and y if they are equal: of two zeros the second. From 0 it is the least subnormal number with the sign of y.
- `copysign(x, y)` is x with the sign bit of y. It changes no other bit, of a NaN either.
- `fdim(x, y)` is x - y, rounded once, and 0 for x <= y.
- `fmax` and `fmin` give the larger and the smaller number. -0 lies below 0, and one NaN, a signaling one too, gives the other number.

Where a NaN comes out, but for `copysign`, it is quiet and has its sign and its other bits, and of two NaNs it is the second. Without `device_math.h` these are the C library's, and on an ARM host that takes a
signaling NaN for the result of `fmax` and `fmin`, and the first of two NaNs in some cases. With it they are the steps of CUDA's own functions.

| x, y | `nextafter` | `fdim` | `fmax` | `fmin` | |
|---|---|---|---|---|---|
| 0000000000000000, 8000000000000000 | 8000000000000000 | 0000000000000000 | 0000000000000000 | 8000000000000000 | both zeros |
| 8000000000000000, 0000000000000001 | 0000000000000001 | 0000000000000000 | 0000000000000001 | 8000000000000000 | from -0 up |
| 0000000000000001, 8000000000000000 | 0000000000000000 | 0000000000000001 | 0000000000000001 | 8000000000000000 | down to 0, with the sign of x |
| 000FFFFFFFFFFFFF, 0010000000000000 | 0010000000000000 | 0000000000000000 | 0010000000000000 | 000FFFFFFFFFFFFF | up to 2^-1022 |
| 0010000000000000, 0000000000000000 | 000FFFFFFFFFFFFF | 0010000000000000 | 0010000000000000 | 0000000000000000 | and down from it |
| 7FEFFFFFFFFFFFFF, 7FF0000000000000 | 7FF0000000000000 | 0000000000000000 | 7FF0000000000000 | 7FEFFFFFFFFFFFFF | to infinity |
| 7FF0000000000001, 3FF0000000000000 | 7FF8000000000001 | 7FF8000000000001 | 3FF0000000000000 | 3FF0000000000000 | a signaling NaN |
| 7FF0000000000001, 7FF8000012345678 | 7FF8000012345678 | 7FF8000012345678 | 7FF8000012345678 | 7FF8000012345678 | two NaNs |

`pairs.txt` has 668 pairs with a GB10's answers: the words of x and y, those of the five functions in the order of the title, and a mark. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give the same, each with and without
`-ftz=true`, which has no part in FP64. The pairs are zeros, both sides of 2^-1022, of 1, of the largest number and of some other powers of two, infinity and NaNs, against each other with all signs, and
pairs whose difference is a tie or is around 2^-1022.

The comparison is bit for bit. The mark is `exact` for the 524 pairs without a NaN, whose answers `check.py` also computes from the definitions, and `gb10` for the other 144.

```sh
python3 -IB tests/pairs_double/check.py            # this tree
python3 -IB tests/pairs_double/check.py PREFIX     # the include directory of an installed package
bash tests/pairs_double/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both FP32 modes, and asks the five functions and those of `std`. The controls are the expected words with the last bit turned, and copies of the
header with another rule. The one that steps in the wrong direction has to be refused for exactly the pairs where `nextafter` takes a step from a number that is not 0. The others give x for two zeros, step from 0 to
2^-1022 or without the sign of y, step over the subnormal numbers, take the first of two NaNs, keep a signaling one, subtract plainly for `fdim`, compare plainly for `fmax`, give y for two zeros in `fmin`, or let a
signaling NaN win in `fmax`.
