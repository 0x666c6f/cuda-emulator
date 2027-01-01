# Where the answer for a small number first is not the number itself

For x near 0 `sinf(x)`, `tanf(x)`, `asinf(x)`, `atanf(x)`, `sinhf(x)`, `tanhf(x)` and `log1pf(x)` are x, up to some number. For `sinf`, `asinf` and `sinhf` they are x
once more right above 2^-11, where the numbers lie twice as far apart. `points.txt` has a GB10's answers for 160 inputs, the four on each side of each of the 20 places where such a range ends.

| Function | Last input that is its answer | The next input | Its answer |
|---|---|---|---|
| `sinf` | 39E89769 (0.000443633) | 39E8976A | 39E89769 |
| `tanf` | 39B89BAE (0.0003521121) | 39B89BAF | 39B89BB0 |
| `asinf` | 39E896CB (0.0004436284) | 39E896CC | 39E896CD |
| `atanf` | 39B89BD1 (0.0003521131) | 39B89BD2 | 39B89BD1 |
| `sinhf` | 39E89767 (0.0004436329) | 39E89768 | 39E89769 |
| `tanhf` | 39B89BE6 (0.0003521137) | 39B89BE7 | 39B89BE6 |
| `log1pf` | 33B504F3 (8.42937e-8) | 33B504F4 | 33B504F3 |
| `log1pf` | B3B504F3 (-8.42937e-8) | B3B504F4 | B3B504F5 |
| `sinf` | 3A128600 (0.0005589426) | 3A128601 | 3A128600 |
| `asinf` | 3A12859B (0.0005589367) | 3A12859C | 3A12859D |
| `sinhf` | 3A1285FF (0.0005589425) | 3A128600 | 3A128601 |

The other functions have the same places for negative x, with the other sign of the answer.

Each line has the function, the word of x, the answer, and `last` at the last input before such a place. The words were captured on a GB10 with CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) for `sm_121a`, with subnormals kept and with
`-ftz=true`; all four are the same. The regular test compares 2^20 inputs, mostly each 4,097th word, and has none next to these places, so it passes with each of them one input early or late.

```sh
python3 -IB tests/itself_steps/check.py            # this tree
python3 -IB tests/itself_steps/check.py PREFIX     # the include directory of an installed package
bash tests/itself_steps/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks each function by its name, without the f, and by that of `std`. The controls are the expected words with the last bit turned, and copies of
the header that give the number itself for one input less or one more. Each has to be refused for exactly the inputs that it changes: 60 of the 480 answers.
