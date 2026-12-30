# logbf at its edges

`logbf(x)` is the exponent of x as a number: 2 to that power is the largest power of two that is not above the magnitude of x. The sign of x does not matter. 0 gives -infinity, both infinities give infinity, and a NaN
gives the GPU's own NaN. It differs from `ilogbf` there, which gives whole numbers for them, and from `frexpf`, whose exponent is one larger.

`numbers.txt` has 1,672 inputs: the words of x, of the answer with subnormals kept and of the one with `-ftz=true`, and a mark. The inputs, each with both signs, are

- 0, infinity, five NaNs, two of them signaling, 1.5 and the largest number,
- each power of two from 2^-149 to 2^127, and
- the neighbors of each on both sides.

| x | Subnormals kept | `-ftz=true` | |
|---|---|---|---|
| 80000000 | FF800000 | FF800000 | -0: -infinity |
| 00000001 | C3150000 | FF800000 | the least subnormal number: -149, or 0 as input |
| 807FFFFF | C2FE0000 | FF800000 | the largest one, negative: -127 |
| 00800000 | C2FC0000 | C2FC0000 | 2^-126 |
| 3F7FFFFF | BF800000 | BF800000 | just below 1: -1 |
| BF800000 | 00000000 | 00000000 | -1: 0, with no sign |
| 7F7FFFFF | 42FE0000 | 42FE0000 | the largest number: 127 |
| FF800000 | 7F800000 | 7F800000 | -infinity: infinity |
| 7F800001 | 7FFFFFFF | 7FFFFFFF | a NaN |

The answers are a GB10's: `tests/fast_math/golden.txt` has a digest of its answers for all 2^32 inputs in each mode, and the program that wrote this table gives both. Those are of CUDA 13.0 (V13.0.88);
13.5 (V13.5.79) gave the same answers for all inputs. The mark is `exact` for the 1,662 inputs that are not a NaN, whose answers also follow from the definition, and `gb10` for the 10 NaNs.

```sh
python3 -IB tests/logb_edges/check.py            # this tree
python3 -IB tests/logb_edges/check.py PREFIX     # the include directory of an installed package
bash tests/logb_edges/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, asks `logbf`, `logb` and `std::logb`, and compares bit for bit. The controls are the expected words with the last bit turned, and
copies of the header with another rule. The one whose exponent is one too large has to be refused for exactly the inputs that have an exponent. The others miss it for subnormal numbers alone or for 2^-126 alone,
or give infinity for 0, -infinity for itself, 128 for infinity and NaN, or a NaN for negative numbers.
