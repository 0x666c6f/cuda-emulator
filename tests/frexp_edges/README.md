# frexpf at its edges

`frexpf(x, &n)` splits x into a fraction from 0.5 up to 1, with the sign of x, and a power of two: x is the fraction times 2^n. 0 keeps its sign and has n = 0. Infinity gives itself and a NaN the GPU's own NaN,
both with n = 0 on a GB10; CUDA's documentation leaves n open for them.

`numbers.txt` has 1,672 inputs: the word of x, the fraction and the exponent with subnormals kept, the same with `-ftz=true`, and a mark. The inputs, each with both signs, are

- 0, infinity, five NaNs, two of them signaling, 1.5 and the largest number,
- each power of two from 2^-149 to 2^127, and
- the neighbors of each on both sides.

| x | Subnormals kept | `-ftz=true` | |
|---|---|---|---|
| 80000000 | 80000000, 0 | 80000000, 0 | -0 |
| 00000001 | 3F000000, -148 | 00000000, 0 | the least subnormal number |
| 807FFFFF | BF7FFFFE, -126 | 80000000, 0 | the largest one, negative |
| 00800000 | 3F000000, -125 | 3F000000, -125 | 2^-126 |
| 3F7FFFFF | 3F7FFFFF, 0 | 3F7FFFFF, 0 | just below 1 |
| 3F800000 | 3F000000, 1 | 3F000000, 1 | 1 |
| 7F7FFFFF | 3F7FFFFF, 128 | 3F7FFFFF, 128 | the largest number |
| FF800000 | FF800000, 0 | FF800000, 0 | -infinity |
| 7F800001 | 7FFFFFFF, 0 | 7FFFFFFF, 0 | a NaN |

The answers are a GB10's: `tests/fast_math/golden.txt` has digests of its fractions and exponents for all 2^32 inputs in both modes, and the program that wrote this table gives all four digests. Those are of
CUDA 13.0 (V13.0.88); 13.5 (V13.5.79) gave the same answers for all inputs. The mark is `exact` for the 1,660 numbers, whose answers also follow from the definition, and `gb10` for the 12 infinities and NaNs.

```sh
python3 -IB tests/frexp_edges/check.py            # this tree
python3 -IB tests/frexp_edges/check.py PREFIX     # the include directory of an installed package
bash tests/frexp_edges/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, asks `frexpf`, `frexp` and `std::frexp`, and compares the fraction bit for bit and the exponent. The controls are the expected
exponents made one larger, and copies of the header with another rule. The one whose exponent is one too large has to be refused for exactly the inputs that have an exponent. The others count the exponent as
`ilogbf` does, miss it for subnormal numbers alone or for 2^-126 alone, lose the sign of the fraction or of 0, or give infinity and NaN an exponent.
