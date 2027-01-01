# tgammaf where it gets subnormal or 0 beside its poles

Between its poles `tgammaf(x)` gets small for x below -34, and near a pole it is large again. So beside -36 and -37 it goes from subnormal to normal numbers and back within a few inputs, and beside -41 from 0 to the least subnormal number and back. The sign is another one on the two sides of a pole.

| The last input before a change | Subnormals kept | `-ftz=true` | The next input | Subnormals kept | `-ftz=true` |
|---|---|---|---|---|---|
| C20FFFC4 (-35.99977) | 007FFF4A | 00000000 | C20FFFC5 | 00822A36 | 00822A36 |
| C210003B (-36.000225) | 8081F44B | 8081F44B | C210003C | 807FC961 | 80000000 |
| C213FFFE (-36.999992) | 8067B2F0 | 80000000 | C213FFFF | 80CF6526 | 80CF6526 |
| C2140001 (-37.000004) | 00CF63AD | 00CF63AD | C2140002 | 0067B179 | 00000000 |
| C223FFF4 (-40.999954) | 80000000 | 80000000 | C223FFF5 | 80000001 | 80000000 |
| C224000B (-41.000042) | 00000001 | 00000000 | C224000C | 00000000 | 00000000 |

`points.txt` has 43 inputs, up to four on each side of each change: the word of x, the answer with subnormals kept, the one with `-ftz=true`, and `last` at the last input before a change. They are a GB10's, captured for `sm_121a` with CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), which give the same.

The regular test compares 2^20 inputs, mostly each 4,097th word. It passes with each of the six changes one input late. A scan with the emulator has 14 such changes from -2 to -60; the other eight are not here.

```sh
python3 -IB tests/tgamma_steps/check.py            # this tree
python3 -IB tests/tgamma_steps/check.py PREFIX     # the include directory of an installed package
bash tests/tgamma_steps/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `tgammaf`, `tgamma` and `std::tgamma`: 129 answers. The controls are the expected words with the last bit turned, and copies of the header with each change one input early or late, without
the sign, or with the other one. Each is refused for exactly the answers that it changes.
