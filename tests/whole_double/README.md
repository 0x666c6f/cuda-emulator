# trunc, floor, ceil, rint, nearbyint, round, lrint, llrint, lround and llround of a double

They round a `double` to a whole number: toward zero, down, up, to the nearest with a half to the even one (`rint`, `nearbyint`, `lrint` and `llrint`), and to the nearest with a half away from zero (`round`,
`lround` and `llround`). As a `double` a result of 0 has the sign of x, and a NaN gets quiet and keeps its other bits. As an integer the result is the nearest end of the range past it, and -2^63 for a NaN.
Without `device_math.h` they are the C library's, and on an ARM host that gives the integer 0 for a NaN. With it they work on the word of x, and the host's library and rounding mode have no part in them.

| x | `trunc` | `rint`, `nearbyint` | `round` | `lrint` | `lround` | |
|---|---|---|---|---|---|---|
| 8000000000000000 | 8000000000000000 | 8000000000000000 | 8000000000000000 | 0 | 0 | -0 |
| 3FDFFFFFFFFFFFFF | 0000000000000000 | 0000000000000000 | 0000000000000000 | 0 | 0 | just below 0.5 |
| BFE0000000000000 | 8000000000000000 | 8000000000000000 | BFF0000000000000 | 0 | -1 | -0.5: a tie |
| 3FF8000000000000 | 3FF0000000000000 | 4000000000000000 | 4000000000000000 | 2 | 2 | 1.5: a tie |
| C004000000000000 | C000000000000000 | C000000000000000 | C008000000000000 | -2 | -3 | -2.5: a tie |
| 432FFFFFFFFFFFFF | 432FFFFFFFFFFFFE | 4330000000000000 | 4330000000000000 | 2^52 | 2^52 | 2^52 - 0.5, the last tie |
| 43E0000000000000 | the same | the same | the same | 2^63 - 1 | 2^63 - 1 | 2^63: past the range |
| 7FF0000000000001 | 7FF8000000000001 | 7FF8000000000001 | 7FF8000000000001 | -2^63 | -2^63 | a signaling NaN |

`numbers.txt` has 422 inputs with a GB10's answers: the word of x, those of `trunc`, `floor`, `ceil`, `rint`, `round`, `lrint` and `lround`, and a mark. `nearbyint` is `rint` on a GB10 for all inputs tried, and
`llrint` and `llround` are `lrint` and `lround`. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give the same, each with and without `-ftz=true`, which has no part in FP64. The inputs, each with both signs, are zeros,
subnormal numbers, 1/4, the whole numbers from 1 to 17 and the halves between them with their neighbors, powers of two up to 2^53 with the halves beside them, the ends of an `int` and of a `long long`, larger numbers,
infinity and six NaNs.

The mark is `exact` for the 378 inputs below 2^63, whose answers `check.py` also computes from the definitions with whole fractions, and `gb10` for the others.

```sh
python3 -IB tests/whole_double/check.py            # this tree
python3 -IB tests/whole_double/check.py PREFIX     # the include directory of an installed package
bash tests/whole_double/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both FP32 modes, asks the ten functions and those of `std`, and compares bit for bit. The controls are the expected words with the last bit
turned, and copies of the header with another rule. Five put one rule in the place of another, such as halves away from zero for `nearbyint`, and have to be refused for exactly the inputs where the two differ.
The others round halves to the odd number or toward zero, or 0.5 up, lose the sign of 0, take 2^51 and above as whole, keep a signaling NaN, give the integer 0 for a NaN, or the least integer past both ends.
