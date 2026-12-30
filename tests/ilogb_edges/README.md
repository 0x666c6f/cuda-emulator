# ilogbf at its edges

`ilogbf(x)` is the exponent of x as an `int`: the whole number e with 2^e <= |x| < 2^(e + 1). A subnormal number has its own exponent, not that of its bits. With `-ftz=true` it counts as 0.

`numbers.txt` has 1,672 inputs with a GB10's answers: the word of x, the answer with subnormals kept and the one with `-ftz=true`. The inputs, each with both signs, are 0, infinity, five NaNs, two of them
signaling, 1.5, the largest number, and each power of two from 2^-149 to 2^127 with its neighbors on both sides.

| x | Subnormals kept | `-ftz=true` | |
|---|---|---|---|
| 80000000 | -2147483648 | -2147483648 | -0 |
| 00000001 | -149 | -2147483648 | the least subnormal number |
| 003FFFFF | -128 | -2147483648 | just below 2^-127 |
| 00400000 | -127 | -2147483648 | 2^-127 |
| 807FFFFF | -127 | -2147483648 | the largest subnormal number, negative |
| 00800000 | -126 | -126 | 2^-126 |
| 3F7FFFFF | -1 | -1 | just below 1 |
| 7F7FFFFF | 127 | 127 | the largest number |
| FF800000 | 2147483647 | 2147483647 | -infinity |
| 7F800001 | -2147483648 | -2147483648 | a NaN |

The answers are a GB10's: `tests/device_math/golden.txt` has digests of its `ilogbf` for all 2^32 inputs in both modes, made by CUDA 13.0 and by 13.5, which are the same. The header gives them for all inputs, and
this table is out of these. That test compares digests and needs a build of the emulator; this one names the input, and works from an installed package too. All answers also follow from the bits, which
`check.py` works out again.

```sh
python3 -IB tests/ilogb_edges/check.py            # this tree
python3 -IB tests/ilogb_edges/check.py PREFIX     # the include directory of an installed package
bash tests/ilogb_edges/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `ilogbf`, `ilogb` and `std::ilogb`. The controls are the expected numbers with the last bit turned, and copies of the
header whose exponent is one too large, for all or for subnormal numbers alone, is the bare field of the bits, is -126 for each subnormal number, is one too small for 2^-126, or that answer 0, NaN or infinity
in another way. Each has to be refused for exactly the inputs whose answer it changes.
