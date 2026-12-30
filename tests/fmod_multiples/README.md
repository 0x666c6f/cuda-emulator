# fmodf for x of 2^23 * y and 2^24 * y

`fmodf(x, y)` is 0 with the sign of x where x is a whole multiple of y. The GPU estimates the quotient with an approximate reciprocal and corrects it by the rest that is left. For x = 2^23 * y the estimate is one
too large for 230,285 of the 8,388,608 mantissas of y. The rest is then exactly -|y|, and the quotient has to go down by one and not by two. Above 2^23 * |y| another way begins, which finds the quotient in
steps: the short way is off for as many mantissas at 2^24 * y.

`pairs.txt` has 683 such pairs with a GB10's answers: the words of x and y, the answer with subnormals kept and the one with `-ftz=true`, and a mark. It is `large` for the 522 pairs with x = 2^23 * y and `far`
for the 161 with 2^24 * y.

| x, y | `fmodf(x, y)` | |
|---|---|---|
| 4AEF4042, 3F6F4042 | 00000000 | 2^23 * y: 0, not y |
| CAE693C2, BF6693C2 | 80000000 | the sign is that of x |
| 4DEAF9D0, 41EAF9D0 | 00000000 | 2^24 * y |

The answers are a GB10's: `tests/fast_math/golden.txt` has digests of its `fmodf` for 2^32 pairs in both modes. The emulator gives both, and the 683 pairs are out of these: all for which one of the first two
controls below has another answer. The digests are of CUDA 13.0 (V13.0.88); 13.5 (V13.5.79) gave the same answers. Each word is also the exact rest, which `check.py` works out in whole fractions.

The regular test compares 2^20 of the pairs and `tests/fmod_edges` 888 by name, some with x = 2^23 * y too, but for no y where the estimate is off. Both pass with either control: `fmodf` then gives y in the
place of 0.

```sh
python3 -IB tests/fmod_multiples/check.py            # this tree
python3 -IB tests/fmod_multiples/check.py PREFIX     # the include directory of an installed package
bash tests/fmod_multiples/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `fmodf`, `fmod` and `std::fmod`. The controls are a copy of the header that corrects the quotient twice for a rest of
-|y|, one that takes the short way up to 2^24 * |y|, and the expected words with the last bit turned. The two copies have to be refused for exactly the pairs with their mark.
