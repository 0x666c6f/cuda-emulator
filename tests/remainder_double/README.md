# remainder, fmod and remquo of a double

`fmod(x, y)` is what is left of x after y was taken away as often as it goes, and has the sign of x. `remainder(x, y)` takes the nearest quotient, a half to the even one, and `remquo(x, y, &q)` gives the last three
bits of that quotient as well, with its sign. All of them are exact. Without `device_math.h` they are the C library's. With it they are a long division of the significands, as in CUDA's own functions.

| x, y | `fmod` | `remainder`, `remquo` | Quotient | |
|---|---|---|---|---|
| 3FF8000000000000, 4008000000000000 | 3FF8000000000000 | 3FF8000000000000 | 0 | a tie: the quotient 0 is even |
| 3FF8000000000000, 3FF0000000000000 | 3FE0000000000000 | BFE0000000000000 | 2 | a tie: 2 and not 1 |
| C004000000000000, 3FF0000000000000 | BFE0000000000000 | BFE0000000000000 | -2 | a tie: -2, and a negative rest |
| 4008000000000000, BFF8000000000000 | 0000000000000000 | 0000000000000000 | -2 | 0 has the sign of x |
| 8000000000000000, 3FF0000000000000 | 8000000000000000 | 8000000000000000 | 0 | -0 |
| 068AA9F1F131CD29, 0000000000000040 | 0000000000000000 | 0000000000000000 | 0 | a far quotient; the C library tried gives -0 |
| 0000000000000003, 8000000000000001 | 0000000000000000 | 0000000000000000 | -3 | subnormal numbers |
| 3FF0000000000000, 7FF0000000000000 | 3FF0000000000000 | 3FF0000000000000 | 0 | y of infinity |
| 3FF0000000000000, 0000000000000000 | FFF8000000000000 | FFF8000000000000 | 0 | y of 0 |
| 7FF0000000000000, 3FF0000000000000 | FFF8000000000000 | FFF8000000000000 | 0 | x of infinity |
| 7FF0000000000001, 3FF0000000000000 | 7FF8000000000001 | 7FF8000000000001 | 0 | a signaling NaN gets quiet |
| 7FF0000000000001, 7FF8000012345678 | 7FF8000012345678 | 7FF8000012345678 | 0 | of two NaNs the second |

`pairs.txt` has 1,620 pairs with a GB10's answers: the words of x and y, of `fmod` and of `remainder`, the quotient of `remquo`, whose rest is that of `remainder` on a GB10 for all pairs tried, and a mark. CUDA 13.0
(V13.0.88) and 13.5 (V13.5.79) give the same, each with and without `-ftz=true`, which has no part in FP64. The pairs are

- zeros, subnormal numbers, 1 and others near it, the largest number, infinity and two NaNs, each against each with all signs,
- ties, x = (k + 1/2) y, with even and odd k up to 2^40 + 1 and with small, common and large y, their neighbors, all signs, and
- random pairs, many of them with a subnormal y and no rest.

For 370 of them the rest is 0, and for 380 the answer of `remainder` is not that of `fmod`.

They are out of 32,940 pairs that a GB10 was asked. The header gives its answers for all of these, bit for bit, with the bits of the quotient and the NaNs.

The comparison is bit for bit. The mark is `exact` for the 1,320 pairs with a number as result, whose answers `check.py` also computes from the definitions with whole fractions, and `gb10` for the 300 with a NaN.

```sh
python3 -IB tests/remainder_double/check.py            # this tree
python3 -IB tests/remainder_double/check.py PREFIX     # the include directory of an installed package
bash tests/remainder_double/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both FP32 modes, and asks the three functions and those of `std`. The controls are the expected words with the last bit turned, and copies of the
header with another rule. The one that takes a half quotient away from zero has to be refused for exactly the ties at an even quotient. The others take a half toward zero or to the odd one, round the quotient down,
lose its sign or keep four bits of it, lose the sign of a rest of 0, take the first of two NaNs, give a NaN with a plus sign for y of 0, or scale subnormal numbers wrongly.
