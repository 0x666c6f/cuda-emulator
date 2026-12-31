# __expf and __exp10f of a small number: 1, up to 8.262958e-8 and 3.588557e-8

`__expf` and `__exp10f` are the functions that `-use_fast_math` takes. For x near 0 their answer is 1. What the GPU computes is 1 for longer than e^x and 10^x rounded once would be, and for negative x the first other answer is not
the number below 1 but the second one.

| Function | Input | Its answer | The next input | Its answer | The exact value rounded once |
|---|---|---|---|---|---|
| `__expf` | 33B17217 (8.262958e-8) | 3F800000 | 33B17218 | 3F800001 | 3F800001 for both |
| `__expf` | B3B17217 (-8.262958e-8) | 3F800000 | B3B17218 | 3F7FFFFE | 3F7FFFFF for both |
| `__exp10f` | 331A209A (3.588557e-8) | 3F800000 | 331A209B | 3F800001 | 3F800001 for both |
| `__exp10f` | B31A209A (-3.588557e-8) | 3F800000 | B31A209B | 3F7FFFFE | 3F7FFFFF for both |

`points.txt` has 32 inputs, the four on each side of each of these places: the function, the word of x, the answer, and `last` at the last input before the place. The words were captured on a GB10 with CUDA 13.0 (V13.0.88) and 13.5
(V13.5.79) for `sm_121a`, with subnormals kept and with `-ftz=true`; all four captures are the same. The regular test compares 2^20 inputs, mostly each 4,097th word, and has none next to these places, so it passes with each of them
one input early or late.

```sh
python3 -IB tests/fast_one/check.py            # this tree
python3 -IB tests/fast_one/check.py PREFIX     # the include directory of an installed package
bash tests/fast_one/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, and builds as Debug and as Release in both modes. The controls are the expected words with the last bit turned, and copies of the header in which each place comes one input early or late, or which
round the exact value once. Each has to be refused for exactly the inputs that it changes.
