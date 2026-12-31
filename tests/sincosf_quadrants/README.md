# __sincosf beside multiples of pi/2

`__sincosf(x, &s, &c)` writes `__sinf(x)` and `__cosf(x)`, each from the GPU's approximate unit. The GPU first makes turns of x, a product with 1/(2 pi) that is cut and not rounded, and the unit cuts the turns to
2^-25. The quarter of the turn follows from what is left, so that it can change a few numbers after the multiple of pi/2: pi/2 lies between 3FC90FDA and 3FC90FDB, and the cosine is not negative before 3FC90FDC.

`numbers.txt` has 658 inputs with a GB10's answers: the words of x, of the sine and of the cosine. The answers are the same with `-ftz=true`. The inputs are, with both signs,

- the 7 numbers around each multiple of pi/2 up to 16 of them, the 3 around each up to 40,
- the 3 around four multiples in a row, one for each quarter, from 2^6, 2^7 and so on up to 2^16 times pi/2, and
- zeros, subnormal numbers, pi/4, 1, large numbers, infinities and NaNs.

| x | Sine | Cosine | |
|---|---|---|---|
| 3FC90FDA | 3F800000 | 00000000 | just below pi/2 |
| 3FC90FDB | 3F800000 | 00000000 | just above it: still the first quarter |
| 3FC90FDC | 3F800000 | 80000000 | the second quarter begins: -0 |
| 3FC90FDD | 3F800000 | B4491200 | and the cosine is negative |
| 40490FDB | 00000000 | BF800000 | pi: +0 |
| 40490FDC | 80000000 | BF800000 | the third quarter: -0 |
| 40FB53D2 | 3F800000 | 80000000 | 5/2 pi: the quarter changes here at once |
| BFC90FDC | BF800000 | 80000000 | below 0 the sine has the other sign and the cosine the same |

The answers are a GB10's: `tests/fast_math/golden.txt` has digests of both results of its `__sincosf` for all 2^32 inputs in both modes. The emulator gives all of them, and this table is out of these. The digests
are of CUDA 13.0 (V13.0.88); 13.5 (V13.5.79) gave the same answers for all inputs. The regular test compares 2^20 inputs, none of them beside pi/2, and passes when the two results are swapped there or are those of
another quarter. Of the numbers next to the first 4,096 multiples of pi/2 with both signs it has 5.

```sh
python3 -IB tests/sincosf_quadrants/check.py            # this tree
python3 -IB tests/sincosf_quadrants/check.py PREFIX     # the include directory of an installed package
bash tests/sincosf_quadrants/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, and builds as Debug and as Release in both modes. The controls are the expected words with the last bit turned, and copies of the headers that swap the results, everywhere or
beside pi/2 alone, take the next quarter, take the one before beside pi/2 alone, or let the second quarter begin one number early: these have to be refused for exactly the answers that they change. One more
rounds the turns up in the place of cutting them.
