# lgammaf where it goes through 0

`lgammaf(x)` is the logarithm of |gamma(x)|. Besides 1 and 2 it goes through 0 on both sides of the poles from -3 to -9, and twice between -3 and -2. The answer is never 0 there: the sign changes from one input to the next, and few bits of the answer are left, so that it shows
how the steps of the function round.

| Between | The last input before the change | Its answer | The next input | Its answer |
|---|---|---|---|---|
| -2 and -3 | C01D3FE4 (-2.4570246) | 34800000 | C01D3FE5 | B4600000 |
| -2 and -3 | C02FDA08 (-2.7476826) | B4800000 | C02FDA09 | 34900000 |
| -3 and -4 | C049306D (-3.1435807) | 35D80000 | C049306E | B4A00000 |
| -8 and -9 | C10FFFFD (-8.999997) | BD199000 | C10FFFFE | 3EBC66E0 |
| -9 and -10 | C1100002 (-9.000002) | 3EBC65A0 | C1100003 | BD199D00 |

`points.txt` has 117 inputs around the 15 places, up to four on each side: the word of x, the answer, and `last` at the last input before a change. The answers are a GB10's, captured for `sm_121a` with CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with subnormals kept and with
`-ftz=true`: all four are the same. The emulator finds no other place where the sign changes, among all numbers and without the poles, than these and 1 and 2.

The regular test compares 2^20 inputs, mostly each 4,097th word. It has 1 and 2 with their neighbors, and none of the inputs beside the 15 places, so it passes with each change one input early or late.

```sh
python3 -IB tests/lgamma_zeros/check.py            # this tree
python3 -IB tests/lgamma_zeros/check.py PREFIX     # the include directory of an installed package
bash tests/lgamma_zeros/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `lgammaf`, `lgamma` and `std::lgamma`: 351 answers. The controls are the expected words with the last bit turned, and copies of the header with each change one input early or late, or without
the sign. Each is refused for exactly the answers that it changes.
