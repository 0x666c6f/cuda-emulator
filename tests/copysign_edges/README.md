# copysignf at its edges

`copysignf(x, y)` is x with the sign of y. It changes the sign bit and no other, for zeros, infinities and NaNs too, and takes the sign of a zero or a NaN y like any other.

`pairs.txt` has 1,532 pairs with a GB10's answers: the words of x and y, the answer, and a mark. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give the same words, and the same ones with subnormals kept and with
`-ftz=true`: a subnormal x stays as it is. The pairs are

- 0, subnormal numbers, 2^-126, 1, the largest number, some of their neighbors, infinity and five NaNs, two of them signaling, each against each with all signs, and
- each bit of the fraction, and powers of two, with all signs.

| x, y | Answer | |
|---|---|---|
| 3F800000, 80000000 | BF800000 | the sign of -0 |
| 00000000, 80000000 | 80000000 | 0 takes a sign too |
| 80000001, 3F800000 | 00000001 | a subnormal number, with `-ftz=true` as well |
| 7F800000, 80000001 | FF800000 | infinity |
| 3F800000, FFC00000 | BF800000 | the sign of a NaN |
| 7F800001, 80000000 | FF800001 | a signaling NaN stays signaling |
| FFC12345, 00000000 | 7FC12345 | a NaN keeps its other bits |

The comparison is bit for bit. The mark is `exact` for the 1,172 pairs whose x is a number: their answers follow from the definition, so they can be checked without a GPU. It is `gb10` for the 360 pairs whose x
is a NaN, since CUDA's documentation does not say which NaN they give.

```sh
python3 -IB tests/copysign_edges/check.py            # this tree
python3 -IB tests/copysign_edges/check.py PREFIX     # the include directory of an installed package
bash tests/copysign_edges/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `copysignf`, `copysign` and `std::copysign`. The controls are the expected words with the last bit turned, and copies of
the header with another rule. The one that takes the sign of x has to be refused for exactly the pairs of unlike signs. The others swap the operands, multiply the signs, test y < 0, give the GPU's one NaN, make a
signaling NaN quiet, or take subnormal numbers for 0.
