# logb and ilogb of a double

`logb(x)` is the exponent of a `double` as a number and `ilogb(x)` the same as an `int`. Without `device_math.h` these are the C library's, and that of an ARM host gives another `ilogb` for 0 and for a NaN.
With the header they are the sequences of CUDA's own functions.

| x | `logb` | `ilogb` | |
|---|---|---|---|
| 8000000000000000 | FFF0000000000000 | -2147483648 | -0: -infinity |
| 0000000000000001 | C090C80000000000 | -1074 | the least subnormal number |
| 800FFFFFFFFFFFFF | C08FF80000000000 | -1023 | the largest one, negative |
| 0010000000000000 | C08FF00000000000 | -1022 | 2^-1022 |
| BFF0000000000000 | 0000000000000000 | 0 | -1: 0, with no sign |
| 7FEFFFFFFFFFFFFF | 408FF80000000000 | 1023 | the largest number |
| FFF0000000000000 | 7FF0000000000000 | 2147483647 | -infinity: infinity |
| 7FF0000000000001 | 7FF8000000000001 | -2147483648 | a signaling NaN gets quiet and keeps its other bits |
| FFF8000012345678 | FFF8000012345678 | -2147483648 | a quiet NaN stays as it is |

The answers are a GB10's, by CUDA's own functions, built by CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), each with and without `-ftz=true`, which has no part in FP64. All four give the same words.

- `numbers.txt` has 548 inputs by name: zeros, each subnormal power of two and every 64th of the others with their neighbors, the ends of the range, infinities and NaNs, each with both signs. A line has the word of x,
  the word of `logb`, `ilogb` and a mark, `exact` for the 532 that also follow from the definition and `gb10` for zeros and NaNs.
- `check.py` has the digest of the answers for all 2,046 powers of two that are not subnormal and their neighbors, 12,276 inputs.

```sh
python3 -IB tests/logb_double/check.py            # this tree
python3 -IB tests/logb_double/check.py PREFIX     # the include directory of an installed package
bash tests/logb_double/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both FP32 modes, and asks `logb`, `std::logb`, `ilogb` and `std::ilogb`. The controls are each expected answer with the last bit turned, and
copies of the header with another rule. The one whose exponent is one too large has to be refused for exactly the inputs that have an exponent, and has to miss the digest. The others miss it for subnormal numbers
alone, take the bare exponent field, take subnormal numbers for 0, give infinity for 0 or -infinity for itself, keep a signaling NaN, give one NaN for all, or give the `ilogb` of the C library on ARM.
