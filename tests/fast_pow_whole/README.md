# __powf of whole numbers

`__powf` is the function that `-use_fast_math` takes for `powf`. The GPU makes it of its approximate log2 and 2^x, so `__powf(5, 2)` is not 25. `points.txt` has a GB10's answers for x from 1 to 20 and y from -10 to 10.

| Call | Answer | | The exact value rounded once |
|---|---|---|---|
| `__powf(5, 2)` | 41C7FFFF | 24.9999981 | 41C80000 |
| `__powf(5, 3)` | 42F9FFFE | 124.999985 | 42FA0000 |
| `__powf(6, 2)` | 420FFFFF | 35.9999962 | 42100000 |
| `__powf(7, 2)` | 42440001 | 49.0000038 | 42440000 |
| `__powf(9, 2)` | 42A20000 | 81 | 42A20000 |
| `__powf(12, 2)` | 430FFFFF | 143.999985 | 43100000 |
| `__powf(5, -1)` | 3E4CCCCD | 0.200000003 | 3E4CCCCD |
| `__powf(20, 10)` | 551502F5 | 1.02399958e13 | 551502F9 |

267 of the 420 answers are not the exact value rounded once.

Each line has x, y and the answer. The words were captured on a GB10 with CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) for `sm_121a`, with subnormals kept and with `-ftz=true`; all four are the same. Of the whole numbers here the regular
test has 0, 1, 2, 3, 4 and 10 with each other, and random pairs, so 365 of these pairs are not among its edges. It passes with a header that has x * x for y = 2 and any other x here.

```sh
python3 -IB tests/fast_pow_whole/check.py            # this tree
python3 -IB tests/fast_pow_whole/check.py PREFIX     # the include directory of an installed package
bash tests/fast_pow_whole/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, and builds as Debug and as Release in both modes. The controls are the expected words with the last bit turned, and copies of the header that round the exact value of whole numbers once, or that have
x * x for y = 2 and the x that the regular test has not. Each has to be refused for exactly the pairs that it changes.
