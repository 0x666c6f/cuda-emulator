# truncf, floorf, ceilf, rintf, nearbyintf and roundf at their edges

They round a number to a whole one: toward zero, down, up, to the nearest with a half to the even one (`rintf` and `nearbyintf`), and to the nearest with a half away from zero. A result of 0 has the sign of x.
Infinities stay as they are, and a NaN gives the GPU's own NaN. With `-ftz=true` a subnormal x is 0 first, so `floorf` and `ceilf` give 0 for it and not -1 or 1.

| x | `truncf` | `floorf` | `ceilf` | `rintf` | `roundf` | |
|---|---|---|---|---|---|---|
| 80000000 | 80000000 | 80000000 | 80000000 | 80000000 | 80000000 | -0 |
| 80000001 | 80000000 | BF800000 | 80000000 | 80000000 | 80000000 | a subnormal number; with `-ftz=true` `floorf` gives 80000000 |
| 3EFFFFFF | 00000000 | 00000000 | 3F800000 | 00000000 | 00000000 | just below 0.5 |
| BF000000 | 80000000 | BF800000 | 80000000 | 80000000 | BF800000 | -0.5 |
| BF7FFFFF | 80000000 | BF800000 | 80000000 | BF800000 | BF800000 | just above -1 |
| C0200000 | C0000000 | C0400000 | C0000000 | C0000000 | C0400000 | -2.5 |
| 40600000 | 40400000 | 40400000 | 40800000 | 40800000 | 40800000 | 3.5 |
| 4AFFFFFF | 4AFFFFFE | 4AFFFFFE | 4B000000 | 4B000000 | 4B000000 | 2^23 - 0.5, the last number with a fraction |
| 4F000001 | 4F000001 | 4F000001 | 4F000001 | 4F000001 | 4F000001 | past the range of an `int` |
| 7F800001 | 7FFFFFFF | 7FFFFFFF | 7FFFFFFF | 7FFFFFFF | 7FFFFFFF | a NaN |

`numbers.txt` has 500 inputs: the word of x, the five answers in the order above with subnormals kept, the same with `-ftz=true`, and a mark. The inputs, each with both signs, are zeros, subnormal numbers, 2^-126,
1/4, the whole numbers from 1 to 17 and the halves between them with their neighbors, powers of two up to 2^24 with their neighbors and the halves beside them, larger ones up to 2^127, the largest number, infinity and
five NaNs, two of them signaling.

The answers are a GB10's: `tests/fast_math/golden.txt` has a digest for each function and mode of its answers for all 2^32 inputs, and the program that wrote this table gives all twelve. Those are of CUDA 13.0
(V13.0.88); 13.5 (V13.5.79) gave the same answers for all inputs. The mark is `exact` for the 490 inputs that are not a NaN, whose answers also follow from the definitions, and `gb10` for the 10 NaNs.

```sh
python3 -IB tests/whole_edges/check.py            # this tree
python3 -IB tests/whole_edges/check.py PREFIX     # the include directory of an installed package
bash tests/whole_edges/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, asks the six functions, their overloads without the f and those of `std`, and compares bit for bit. The controls are the expected
words with the last bit turned, and copies of the header with another rule. Seven of them put one function in the place of another, such as `floorf` for `truncf`, and have to be refused for exactly the inputs where
the two differ. The others add 0.5 with a sum rounded to nearest, lose the sign of 0, go through an int, treat subnormal numbers as in the other mode, or keep a NaN as it is.
