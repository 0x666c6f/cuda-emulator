# signbit, isnan, isinf and isfinite

They ask for a sign or a class of a `double` or a `float` and look at its bits alone: a comparison would miss the sign of -0 and of a NaN. `signbit` and the others are the C++ library's and give a `bool`, as CUDA's
do with libstdc++. Behind them CUDA has names of its own, whose `int` is 1 or 0 on a GB10:

| Name | For | Without `device_math.h`, from glibc on ARM |
|---|---|---|
| `__signbit`, `__signbitf` | a sign | `__signbitf` gives -2147483648 for each negative number |
| `__isnan`, `__isnanf` | a NaN | the same |
| `__isinf`, `__isinff` | an infinity | -1 for -infinity |
| `__finite`, `__finitef` | a number | the same |

With the header they give a GB10's values. `__signbitd`, `__isnand`, `__isinfd`, `__isfinited` and `__isfinitef` are CUDA's names on another system, and nvcc has none of them on Linux.

`words.txt` has 432 lines with a GB10's answers: the word of a `double`, that of a `float`, and for each of the two the answers of `signbit`, `isnan`, `isinf` and `isfinite`. CUDA 13.0 (V13.0.88) and 13.5
(V13.5.79) give the same, each with and without `-ftz=true`, and its own names give the same as the others. A GB10 was asked for 4,032 words of each type, all equal to
the emulator's; the table keeps 432 of them. The first lines have zeros, subnormal numbers, numbers around 1, the largest one, infinity and NaNs, quiet
and signaling ones, among them some whose payload is in the lower half alone, each with both signs. The others are random. All answers also follow from the bits, and `check.py` compares them.

```sh
python3 -IB tests/sign_class/check.py            # this tree
python3 -IB tests/sign_class/check.py PREFIX     # the include directory of an installed package
bash tests/sign_class/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both FP32 modes, and asks the four functions, those of `std`, and CUDA's names. The controls are the opposite of each answer, x < 0 in the place of
`signbit`, and copies of the header with another rule. x < 0 has to be refused for exactly each -0 and each NaN with a sign. The other rules are glibc's two, and wrong bounds for NaNs and for numbers.
