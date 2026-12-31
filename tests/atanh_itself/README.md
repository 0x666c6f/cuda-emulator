# atanhf of small numbers

For x near 0 the GPU's `atanhf(x)` is x for many numbers, and for others one to three numbers beside it: some 13,100 stretches between 2^-25 and 0.0006895959, the last x that is its own answer. The exact atanh x rounded once is another number for
many of them. `points.txt` has a GB10's answers around two such stretches and that last x, with both signs.

| x | `atanhf(x)` | atanh x rounded once | |
|---|---|---|---|
| 368FFFF3 | 368FFFF3 | 368FFFF3 | 4.291529e-6 |
| 368FFFF4 | 368FFFF3 | 368FFFF4 | the first of 13, each the number before x |
| 36900000 | 368FFFFF | 36900000 | the last |
| 36900001 | 36900001 | 36900001 | |
| 38AA5000 | 38AA5000 | 38AA5000 | 8.121134e-5 |
| 38AA5001 | 38AA5002 | 38AA5001 | the first of 15, each the number after x |
| 38AA500F | 38AA5010 | 38AA500F | the last |
| 38AA5010 | 38AA5010 | 38AA5010 | |
| 3A34C5F3 | 3A34C5F4 | 3A34C5F5 | 0.0006895952 |
| 3A34C5F4 | 3A34C5F4 | 3A34C5F6 | the first of the last 12 that are their own answer |
| 3A34C5FF | 3A34C5FF | 3A34C601 | the last |
| 3A34C600 | 3A34C602 | 3A34C602 | |

Each of the 128 lines has the word of x and the answer. The words were captured on a GB10 with CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) for `sm_121a`, with subnormals kept and with `-ftz=true`; all four are the same. The regular
test compares 2^20 inputs, mostly each 4,097th word, and has none beside these places.

```sh
python3 -IB tests/atanh_itself/check.py            # this tree
python3 -IB tests/atanh_itself/check.py PREFIX     # the include directory of an installed package
bash tests/atanh_itself/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `atanhf`, `atanh` and `std::atanh`. The controls are the expected words with the last bit turned, and copies of the header in which each
change of the distance between x and the answer comes one input earlier or later, or which round the exact value once. Each has to be refused for exactly the inputs that it changes.
