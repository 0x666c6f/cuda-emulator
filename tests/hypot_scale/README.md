# hypotf where plain squares fail

`hypotf` scales both numbers by a power of two that fits the larger one, so that no square overflows or gets subnormal. A plain root of x * x + y * y fails from about 2^63.5 on, where the sum gets infinite,
and below 2^-63, where the squares lose places and then get 0, though the length itself is a common number.

`pairs.txt` has 216 pairs with a GB10's `hypotf`: the index of the pair in the regular test, the words of x and y, the answer with subnormals kept, the one with `-ftz=true`, and the kind of pair.

| x, y | Answer in both modes | |
|---|---|---|
| 5F04753A, DFF4FC98 | 5FFDC7EA | above 2^64: the square is infinite |
| DF800034, DF800036 | 5FB5053E | just above 2^64 |
| DF4CDE91, DF4CDE8D | 5F90DD51 | below 2^64: each square is finite, and the sum is not |
| 1F9BC8DD, 1FB240E8 | 1FECBC01 | below 2^-63: the squares are subnormal |
| A0000003, 9FFFFFFE | 203504F5 | on both sides of 2^-63 |
| 1D650585, 205AED1F | 205AF49C | the square of the smaller number alone is subnormal |
| 99F81358, 99B64A73 | 1A19ECC2 | about 2^-76: the squares are 0 or nearly so |
| 7EC4B943, 7ED7C936 | 7F11FFF5 | both below 2^127, the length above it |

The pairs are out of the 2^32 for which `tests/fast_math/golden.txt` has the digests of a GB10's `hypotf`, in both modes. The emulator gives both digests for all of them, so each word here is the GB10's
answer. `tests/hypot_edges` has numbers at the ends of the range and none near 2^64 or 2^-63: a scale that starts a power of two too late passes it. The words are the exact length rounded once, or the number
beside it, since `hypotf` rounds more than once.

```sh
python3 -IB tests/hypot_scale/check.py            # this tree
python3 -IB tests/hypot_scale/check.py PREFIX     # the include directory of an installed package
bash tests/hypot_scale/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `hypotf`, `hypot` and `std::hypot`. The controls are the expected words with the last bit turned, and copies of the
header that take plain squares everywhere, from 2^64 to 2^65, from 2^63 to 2^64, from 2^-64 to 2^-63 or from 2^-63 to 2^-62, or give infinity from 2^127 on. `check.py` works out in whole fractions which
answers each of them changes, and it has to be refused for exactly these.
