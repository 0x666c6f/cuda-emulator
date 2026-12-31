# __tanf beside multiples of pi/2

`__tanf(x)` is `__sinf(x)` times the reciprocal of `__cosf(x)`, all from the GPU's approximate unit. Beside an odd multiple of pi/2 the cosine is a small number, 0 or -0, and the tangent a large number or an
infinity with the sign of that zero. The GPU cuts the turns that it makes of x, so that the sign can change after the multiple: pi/2 lies between 3FC90FDA and 3FC90FDB, and the tangent is +infinity for both.

`numbers.txt` has 754 inputs with a GB10's answers: the word of x and that of the tangent, 94 of them infinite. The answers are the same with `-ftz=true`. The inputs are, with both signs,

- the 25 numbers around pi/2, the 7 around each multiple up to 16 of them, and the 3 or 5 around each up to 41,
- the 3 around four multiples in a row, one for each quarter, from 2^6, 2^7 and so on up to 2^16 times pi/2, and
- zeros, subnormal numbers, pi/4, 1, large numbers, infinities and NaNs.

| x | `__tanf(x)` | |
|---|---|---|
| 3FC90FD9 | 4AA2F7C6 | the largest answer below pi/2 that is not infinite |
| 3FC90FDA | 7F800000 | just below pi/2 |
| 3FC90FDB | 7F800000 | just above it: still +infinity |
| 3FC90FDC | FF800000 | the second quarter begins: -infinity |
| 3FC90FDD | CAA2F7C6 | and the tangent is negative |
| BFC90FDB | FF800000 | -pi/2: each sign the other way |
| BFC90FDC | 7F800000 | |
| BFC90FDD | 4AA2F7C6 | |

The answers are a GB10's: `tests/fast_math/golden.txt` has digests of its `__tanf` for all 2^32 inputs in both modes. The emulator gives both, and this table is out of these. The digests are of CUDA 13.0
(V13.0.88); 13.5 (V13.5.79) gave the same answers for all inputs. The regular test compares 2^20 inputs, none of them beside pi/2, and passes with the sign of the other side there. It also passes when each cosine
of -0 is taken for +0 beside the first 2,048 odd multiples of pi/2.

```sh
python3 -IB tests/tanf_half_pi/check.py            # this tree
python3 -IB tests/tanf_half_pi/check.py PREFIX     # the include directory of an installed package
bash tests/tanf_half_pi/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, and builds as Debug and as Release in both modes. The controls are the expected words with the last bit turned, and copies of the header that take the sign of the other side
beside pi/2 alone, begin the second quarter one number early, take the sign of x, or give the largest number for infinity: these have to be refused for exactly the inputs that they change. One more takes a
cosine of -0 for +0.
