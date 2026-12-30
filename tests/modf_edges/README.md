# modff at its edges

`modff(x, &n)` splits x into a whole number n, x rounded toward zero, and the fraction that is left. Both have the sign of x, also where they are 0. Infinity gives itself as n and a zero with its sign as the
fraction. A NaN gives the GPU's own NaN twice.

`numbers.txt` has 490 inputs: the word of x, the fraction and the whole number with subnormals kept, the same with `-ftz=true`, and a mark. The inputs, each with both signs, are

- 0, subnormal numbers, 2^-126, 1/4, the largest number, infinity and five NaNs, two of them signaling,
- the whole numbers from 1 to 17, the halves between them, and the neighbors of each on both sides,
- powers of two up to 2^24 with their neighbors and the halves beside them, as far as there are any: from 2^23 on each number is whole, and
- 2^25, 2^31, 2^32, 2^63, 2^64 and 2^127 with their neighbors, past the range of the integers.

| x | Fraction and n, subnormals kept | `-ftz=true` | |
|---|---|---|---|
| 80000000 | 80000000, 80000000 | 80000000, 80000000 | -0 |
| 80000001 | 80000001, 80000000 | 80000000, 80000000 | a subnormal number is its own fraction |
| 3F7FFFFF | 3F7FFFFF, 00000000 | 3F7FFFFF, 00000000 | just below 1 |
| BF800000 | 80000000, BF800000 | 80000000, BF800000 | -1: the fraction is -0 |
| 3F800001 | 34000000, 3F800000 | 34000000, 3F800000 | just above 1 |
| C0200000 | BF000000, C0000000 | BF000000, C0000000 | -2.5 |
| 4AFFFFFF | 3F000000, 4AFFFFFE | 3F000000, 4AFFFFFE | 2^23 - 0.5, the last number with a fraction |
| 7F7FFFFF | 00000000, 7F7FFFFF | 00000000, 7F7FFFFF | the largest number |
| FF800000 | 80000000, FF800000 | 80000000, FF800000 | -infinity |
| 7F800001 | 7FFFFFFF, 7FFFFFFF | 7FFFFFFF, 7FFFFFFF | a NaN |

The answers are a GB10's: `tests/fast_math/golden.txt` has digests of its fractions and whole numbers for all 2^32 inputs in both modes, and the program that wrote this table gives all four digests. Those are of
CUDA 13.0 (V13.0.88); 13.5 (V13.5.79) gave the same answers for all inputs. The mark is `exact` for the 480 inputs that are not a NaN, whose answers also follow from the definition, and `gb10` for the 10 NaNs.

```sh
python3 -IB tests/modf_edges/check.py            # this tree
python3 -IB tests/modf_edges/check.py PREFIX     # the include directory of an installed package
bash tests/modf_edges/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, asks `modff`, `modf` and `std::modf`, and compares both words bit for bit. The controls are each of the two expected words with the
last bit turned, and copies of the header with another rule. The one that swaps the outputs has to be refused for exactly the inputs whose two words differ. The others round down or to the nearest, go through an
int, lose the sign of a zero in either output, give a NaN the fraction 0, or treat subnormal numbers as in the other mode.
