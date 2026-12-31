# The fast FP32 functions where they overflow, underflow or first are not 0

`__expf`, `__exp10f`, `__sinf`, `__tanf` and `__sincosf` are the functions that `-use_fast_math` takes. The GPU makes them of one or two approximate instructions. `points.txt` has a GB10's answers for 80 inputs around ten steps,
the four inputs on each side of each.

| Function | Last input before the step | Its answer | The next one, subnormals kept | With `-ftz=true` |
|---|---|---|---|---|
| `__expf` | 42B17217 (88.72283) | 7F7FFF4F | 7F800000 | 7F800000 |
| `__expf` | C2AEAC50 (-87.33655) | 00800000 | 007FFFA6 | 00000000 |
| `__expf` | C2CFF1B3 (-103.97207) | 00000001, or 0 with `-ftz=true` | 00000000 | 00000000 |
| `__exp10f` | 421A209A (38.53184) | 7F7FFFA8 | 7F800000 | 7F800000 |
| `__exp10f` | C217B818 (-37.92978) | 0080002C | 007FFFD3 | 00000000 |
| `__exp10f` | C2349E34 (-45.1545) | 00000001, or 0 with `-ftz=true` | 00000000 | 00000000 |
| `__sinf`, `__tanf` | 34490FDB (1.8725e-7) | 00000000 | 34491200 | 34491200 |
| `__sinf`, `__tanf` | B4490FDB (-1.8725e-7) | 80000000 | B4491200 | B4491200 |

These are not always the steps of `expf` and the others: `expf` first is 0 at C2CFF1B5, and `sinf` of a small number is not 0.

Each line has the function, the word of x, the answers with subnormals kept and with `-ftz=true`, and `last` at the last input before a step. They were captured on a GB10 with CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) for
`sm_121a`, which give the same words. The regular test compares 2^20 inputs, mostly each 4,097th word, and has none next to these steps, so it passes with each of them one input early or late.

```sh
python3 -IB tests/fast_steps/check.py            # this tree
python3 -IB tests/fast_steps/check.py PREFIX     # the include directory of an installed package
bash tests/fast_steps/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `__sinf` also by `__sincosf`. The controls are the expected words with the last bit turned, and copies of the header in which each step
comes one input early or one input late. Each has to be refused for exactly the inputs that it changes: with subnormals kept 12 of the 96 answers, with `-ftz=true` 10.
