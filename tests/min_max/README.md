# CUDA's min and max

`crt/math_functions.h` declares `min` and `max` for 16 pairs of types each: `int`, `long`, `long long` and their unsigned types, each with itself and with its partner, and `float` and `double` in all four ways.
Behind them are `umin`, `umax`, `llmin`, `llmax`, `ullmin` and `ullmax`. `device_math.h` has all 38 with CUDA's types.

| Call | Answer | A plain `b < a ? b : a` or `a < b ? b : a` |
|---|---|---|
| `max(NaN, 1.0f)` | 1 | NaN |
| `max(-0.0f, 0.0f)` | +0 | -0 |
| `min(0.0f, -0.0f)` | -0 | +0 |
| `min(NaN, NaN)` of `float` | 7FFFFFFF | the first one |
| `min(-1, 1u)` | 1, `unsigned` | does not compile as a template for one type |

For numbers they are `fmin` and `fmax`. A `float` beside a `double` becomes a `double`; with `-ftz=true` a subnormal one becomes 0 first. If both are NaN, the answer is the NaN of the `float`, in either order of the
two, and with `-ftz=true` that is 7FFFFFFFE0000000: nvcc makes the converted number the second operand. A signed number beside an unsigned one of its size becomes unsigned.

`forms.h` has the 38 calls and 64 operands of each type: zeros, subnormal numbers, limits, infinities, NaNs, and words without a pattern. `golden.txt` has the digest of a GB10's answers to all 4,096 pairs of each form,
with subnormals kept and with `-ftz=true`. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) gave the same words. `capture.cu` made them, and nvcc confirmed the type of each result there.

```sh
python3 -IB tests/min_max/check.py            # this tree
python3 -IB tests/min_max/check.py PREFIX     # the include directory of an installed package
bash tests/min_max/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
nvcc -std=c++17 -arch=sm_121a -ftz=false tests/min_max/capture.cu -o capture && ./capture > answers.bin  # on a GPU: 32,768 bytes for each form, in the order of golden.txt
```

The check needs g++ and the headers alone. It builds as Debug and as Release in both modes, with `device_math.h` by itself and behind `cuda_emu.h`. The controls are seven copies of the header with a wrong rule, such as a
plain comparison or a signed one, and each has to be refused for exactly the forms that use the rule.

Two numbers of another type that are the same, such as `char`, take the template of `cuda_emu.h` where it is there: the value is right, but the result keeps the type, and CUDA's is an `int`.
Without `device_math.h` that template is also the one for `float`.

`nvcc.h` has the 38 functions without `device_math.h`, from `device_common.h`. The check holds them to the same answers, and `device_math.h` behind them leaves its own out.
