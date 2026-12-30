# fmaf where x * y and z cancel near 2^-126

`fmaf(x, y, z)` is x * y + z, rounded once. Where the two parts cancel, what is left can be 0, a subnormal number or the least normal one, 2^-126. Where nothing is left the answer is
+0. With `-ftz=true` an answer below 2^-126 is 0 with its sign, and one of 2^-126 itself stays.

`sets.txt` has 293 sets with a GB10's answers: the index of the set in `tests/fast_math`, the words of x, y and z, the answer with subnormals kept, the one with `-ftz=true`, and the kind of set.

| Kind | Sets | What it is |
|---|---|---|
| `least` | 189 | the cancellation leaves 2^-126 or -2^-126 exactly |
| `below` | 2 | it leaves the number just below that |
| `cancel` | 86 | it leaves nothing, with z below 2^-100, at 2^-126 or subnormal |
| `tie` | 16 | x * y is 2^-150, half of the least number, and z is 0 or -0: 0 with the sign of the product |

| x, y, z | Subnormals kept | `-ftz=true` | |
|---|---|---|---|
| BF800000, 8C19A4DB, 8C19A4DA | 00800000 | 00800000 | 2^-126 is normal |
| BF800000, 0BEC332C, 0BEC332A | 80800000 | 80800000 | and so is -2^-126 |
| C0000000, 00800000, 00800001 | 807FFFFF | 80000000 | the number just below |
| BF800000, 82353D17, 82353D17 | 00000000 | 00000000 | nothing is left: +0 |
| 3F000000, 00000001, 80000000 | 00000000 | 00000000 | a tie, to 0 |

The sets are out of the 2^32 for which `tests/fast_math/golden.txt` has the digests of a GB10's `fmaf`, in both modes. The emulator gives both digests for all of them, so each word here is the GB10's answer. The
digests are of CUDA 13.0 (V13.0.88); 13.5 (V13.5.79) gave the same answers. Among all these sets there are no more of the kinds `least`, `below` and `tie`.

The regular test compares 2^20 of the sets, and has none of these three kinds. It passes with an `fmaf` that takes what a cancellation leaves for 0 up to 2^-126 in the place of below it, with `-ftz=true`, and
with one that rounds a product of 2^-150 up.

```sh
python3 -IB tests/fma_cancel/check.py            # this tree
python3 -IB tests/fma_cancel/check.py PREFIX     # the include directory of an installed package
bash tests/fma_cancel/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, works out each answer in whole fractions, builds as Debug and as Release in both modes, and asks `fmaf`, `fma` and `std::fma`. The controls are the expected words with the last
bit turned, and copies of the header that take 2^-126 for subnormal, give -0 for what cancels, round the tie up, or round the product first. The copies have to be refused for exactly the sets that they change.
