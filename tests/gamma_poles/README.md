# tgammaf and lgammaf at negative whole numbers

The gamma function has a pole at 0 and at each negative whole number. There `tgammaf` gives NaN and `lgammaf` infinity, between numbers beside them that are finite:

| x | `tgammaf`: the number below x, x, the one above | `lgammaf`: the same |
|---|---|---|
| C0400000 (-3) | 492AAAA7, 7FFFFFFF, C92AAAAF | 415751D4, 7F800000, 415751D5 |
| C2240000 (-41) | 00000006, 7FFFFFFF, 80000006 | C2CB1D7C, 7F800000, C2CB1D78 |
| C2280000 (-42) | 80000000, 7FFFFFFF, 00000000 | C2D2972A, 7F800000, C2D29726 |
| CB000001 (-8388609) | 7FFFFFFF each | 7F800000 each |

From -42 on `tgammaf` is 0 on both sides of a pole, and the pole is still NaN. From -2^23 on each number is a whole one. With `-ftz=true` the subnormal answers of `tgammaf`, beside -38 to -41, are zeros with their sign.

`points.txt` has 150 inputs: -1 to -45, -50, -100, -1000, -8388607 and -8388609, each with the numbers beside it. A line has the word of x, the answer of `tgammaf` with subnormals kept and with `-ftz=true`, the two of `lgammaf`, and `pole` at a whole
number. The answers are a GB10's, captured for `sm_121a` with CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), which give the same.

The regular test compares 2^20 inputs: the words about each power of two, and each 4,097th word. So it has the poles at -1, -2, -4, -8, -16 and -32, and few of the others: it passes with either function having no pole at -3, -5, -6, -7 and
so on.

```sh
python3 -IB tests/gamma_poles/check.py            # this tree
python3 -IB tests/gamma_poles/check.py PREFIX     # the include directory of an installed package
bash tests/gamma_poles/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks each function by its name, without the f, and by that of `std`: 900 answers. The controls are the expected words with the last bit turned, and copies of the
header without poles in one function, with 0 for NaN from -42 on, with `tgammaf` infinite or `lgammaf` NaN at the poles. Each is refused for exactly the answers that it changes.
