# cbrtf at the cubes of whole numbers

`cbrtf` of a GB10 is not always the nearest number to the root, but of each cube from 1 to 256 * 256 * 256, and of its negative, it is exactly the whole number. The numbers beside a cube mostly have the same answer, since the root of three neighbors or so rounds to one number.

| x | `cbrtf(x)` | Beside it |
|---|---|---|
| C1D80000 (-27) | C0400000 (-3) | the same on both sides |
| C2800000 (-64) | C0800000 (-4) | C27FFFFF gives C07FFFFF |
| C4A66000 (-1331) | C1300000 (-11) | C4A66001 gives C1300001 |

`points.txt` has the 256 negative cubes with the number on each side: the word of x, the answer, and `cube` at a cube. The answers are a GB10's, captured for both signs for `sm_121a` with CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with subnormals kept and with `-ftz=true`: all four are the same, and
positive numbers have the same answers without the sign.

The regular test compares 2^20 inputs, the words about each power of two and each 4,097th word. It has nine of these cubes, those of powers of two, and passes when each other one is one place off.

```sh
python3 -IB tests/cbrt_cubes/check.py            # this tree
python3 -IB tests/cbrt_cubes/check.py PREFIX     # the include directory of an installed package
bash tests/cbrt_cubes/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `cbrtf`, `cbrt` and `std::cbrt` for both signs: 4,608 answers. The controls are the expected words with the last bit turned, and copies of the header in which a cube is one place off or has the answer of the
number on one side of it, or in which the sign is lost. Each is refused for exactly the answers that it changes.
