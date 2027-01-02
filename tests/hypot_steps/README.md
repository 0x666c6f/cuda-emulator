# hypotf where the smaller number first shows

Beside a much larger number a small one does not change the length. From one number on, the answer is the next number after the larger one. `hypotf` rounds more than once, so a GB10 does not take that step where the exact length does:

| Larger number | Last one that does not show | First one that does | The step |
|---|---|---|---|
| 3F800000 (1) | 39DDB3D6 | 39DDB3D7 | `late`: the exact length is nearer to 3F800001 from 39B504F4 on |
| 3FC00000 (1.5) | 39B504F3 | 39B504F4 | `early`: the exact length is still nearer to 3FC00000 |
| 40400000 (3) | 3A3504F3 | 3A3504F4 | `early` |
| 407FFFFF | 3A9CC470 | 3A9CC471 | `late`, to 40800000 |

`points.txt` has 54 larger numbers, 18 each near 1, 2^60 and 2^-60, over two powers of two: the eighths from 1 to 1.875, and the number below 2, for both. For each it has the two smaller numbers before the step and the two after it: the words of the larger and the smaller number, the answer, and the
kind of step. It is late for 30 and early for 24. The answers are a GB10's, captured in both orders and with a negative smaller number for `sm_121a` with CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with subnormals kept and with `-ftz=true`: all of them are the same.

`tests/hypot_edges` has both sides of late steps and no early one, and the regular test meets no early step so closely: a header whose early steps are one word late passes both.

```sh
python3 -IB tests/hypot_steps/check.py            # this tree
python3 -IB tests/hypot_steps/check.py PREFIX     # the include directory of an installed package
bash tests/hypot_steps/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `hypotf`, `hypot` and `std::hypot` in both orders and with all signs: 5,184 answers. The controls are the expected words with the last bit turned, and copies of the header that round the exact length once, take
each step one word late or one word early, or only the early ones one word late. Each is refused for exactly the answers that it changes.
