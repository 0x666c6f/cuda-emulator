# __expf and __exp10f of whole numbers

`__expf` and `__exp10f` are the functions that `-use_fast_math` takes. The GPU makes them of a multiplication and its approximate 2^x, so `__exp10f(2)` is not 100. `points.txt` has a GB10's answers for the whole numbers from -104 to 88 and
from -46 to 38, from the first answer 0 to the last finite one.

| Call | Answer | | The exact value rounded once |
|---|---|---|---|
| `__exp10f(1)` | 41200000 | 10 | 41200000 |
| `__exp10f(2)` | 42C7FFFF | 99.9999924 | 42C80000 |
| `__exp10f(3)` | 4479FFFE | 999.999878 | 447A0000 |
| `__exp10f(5)` | 47C34FFD | 99999.9766 | 47C35000 |
| `__exp10f(10)` | 501502F5 | 9.9999959e9 | 501502F9 |
| `__exp10f(-3)` | 3A831270 | 0.00100000016 | 3A83126F |
| `__exp10f(-22)` | 1AF1C93B | 1.00000369e-22 | 1AF1C901 |
| `__expf(1)` | 402DF854 | 2.71828175 | 402DF854 |
| `__expf(10)` | 46AC14F0 | 22026.4688 | 46AC14EE |
| `__expf(88)` | 7EF88299 | 1.65163322e38 | 7EF882B7 |

168 of the 193 answers of `__expf` and 76 of the 85 of `__exp10f` are not the exact value rounded once. Of the powers of ten that are not 0, only 0.1, 1, 10 and 1e-41 to 1e-45 are.

Each line has the function, the whole number, and the answers with subnormals kept and with `-ftz=true`, which differ where the answer is subnormal. The words were captured on a GB10 with CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) for
`sm_121a`, which give the same. The regular test compares 2^20 inputs. Of the whole numbers here they have 0 and the powers of two, so it passes with a header that has 1000 for `__exp10f(3)`.

```sh
python3 -IB tests/fast_exp_whole/check.py            # this tree
python3 -IB tests/fast_exp_whole/check.py PREFIX     # the include directory of an installed package
bash tests/fast_exp_whole/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, and builds as Debug and as Release in both modes. The controls are the expected words with the last bit turned, and copies of the header that round the exact value of whole numbers once, or do so for
`__exp10f` of 3, 5, 6, 7, 9 and 10 alone. Each has to be refused for exactly the inputs that it changes.
