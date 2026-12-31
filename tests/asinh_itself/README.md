# asinhf of small numbers

For x near 0 the exact asinh x is so close to x that, rounded once, it is x. The GPU's `asinhf(x)` is x for most of them too, but for some it is the number before x: a few single ones from 2^-23 on, then stretches that get longer
and more frequent. The last x that is its own answer is 3A388DB4. `points.txt` has a GB10's answers beside the ends of three such stretches, with both signs.

| x | `asinhf(x)` | |
|---|---|---|
| 352953FC | 352953FC | 6.307962e-7 |
| 352953FD | 352953FC | one alone |
| 352953FE | 352953FE | |
| 36E123C4 | 36E123C4 | 6.709686e-6 |
| 36E123C5 | 36E123C4 | the first of 16 |
| 36E123D4 | 36E123D3 | the last |
| 36E123D5 | 36E123D5 | |
| 3A388DB3 | 3A388DB2 | 0.0007040158 |
| 3A388DB4 | 3A388DB4 | the last x that is its own answer |
| 3A388DB5 | 3A388DB4 | |

Each of the 78 lines has the word of x and the answer. The words were captured on a GB10 with CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) for `sm_121a`, with subnormals kept and with `-ftz=true`; all four are the same. The regular
test compares 2^20 inputs, mostly each 4,097th word, and has none beside these three stretches.

```sh
python3 -IB tests/asinh_itself/check.py            # this tree
python3 -IB tests/asinh_itself/check.py PREFIX     # the include directory of an installed package
bash tests/asinh_itself/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `asinhf`, `asinh` and `std::asinh`. The controls are the expected words with the last bit turned, and copies of the header in which these
stretches are longer or shorter by one input at each end, or which round the exact value once. Each has to be refused for exactly the inputs that it changes.
