# fmaf at its edges

`fmaf(x, y, z)` is x * y + z, rounded once to the nearest number, a tie to the even one. With `-ftz=true` subnormal operands are 0, and so is an answer below 2^-126 before the rounding.

`sets.txt` has 329 sets with a GB10's answers: the index of the set in the regular test, the words of x, y and z, the answer with subnormals kept, the one with `-ftz=true`, and the kind of set.

| x, y, z | Subnormals kept | `-ftz=true` | |
|---|---|---|---|
| BF800001, BFC00000, 80800000 | 3FC00001 | 3FC00001 | just below a tie: rounded to a `double` first it is the tie, and the answer 3FC00002 |
| BFC00000, 80000001, 80000000 | 00000002 | 00000000 | a tie between subnormal numbers |
| 11540AC6, 22324E12, 80800000 | 80800000 | 80000000 | -2^-126 only after the rounding, so flushed |
| BF7FFFFF, 88F01466, 88F01460 | 00050FEC | 00000000 | the difference of two close numbers is subnormal |
| BF7FFFFF, BF800007, BF80000B | B5100001 | B5100001 | what the rounding of the product alone would lose |
| BF800000, 4B000000, 4B000000 | 00000000 | 00000000 | x * y is -z: 0 without a sign |
| 00000001, 803E62BA, 80000000 | 80000000 | 80000000 | -0 |
| 7855E7B0, BFDC09F4, FF7FFFFF | FF800000 | FF800000 | overflow, by z alone |
| 80000000, FF800000, C498E000 | 7FFFFFFF | 7FFFFFFF | 0 times infinity |
| 76FC9A14, 76FC9A12, 7FD4594A | 7FFFFFFF | 7FFFFFFF | a NaN: the GPU's one NaN |

There are 23 or 24 sets of most kinds, 27 of `rounded-twice` and 16 of `z-below-half`. For 74 of the 329 the two modes give different answers.

The sets are out of the 2^32 for which `tests/fast_math/golden.txt` has the digests of a GB10's `fmaf`, in both modes. The emulator gives both digests for all of them, so each word here is the GB10's answer. The
regular test takes 2^20 of these sets and compares one digest. These are kept by name, and need no build of the emulator. All words also follow from the definition above, which `check.py` works out in whole
fractions, but for the bits of a NaN.

```sh
python3 -IB tests/fma_edges/check.py            # this tree
python3 -IB tests/fma_edges/check.py PREFIX     # the include directory of an installed package
bash tests/fma_edges/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `fmaf`, `fma` and `std::fma`. The controls are the expected words with the last bit turned, and copies of the header with
another rule. The one that rounds to a `double` first has to be refused for exactly the sets where the definition gives another answer: 27 with subnormals kept and 47 with `-ftz=true`. The others round the
product first, flush after the rounding, treat subnormal numbers as in the other mode, round toward zero, lose the sign of a 0, or give z for infinity times 0.
