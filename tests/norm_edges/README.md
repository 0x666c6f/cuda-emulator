# rnormf where it goes over to infinity

`rnormf` is infinite for a length of 2^-128 (00200000) and below, and finite from a little above on. With subnormals kept that is a place among the subnormal lengths.
The sample of [`device_math_*`](../device_math/README.md) comes near it from one side alone: its nearest vector below is 688 words away (858 with more than one number), and none gives a result from 7F7FFFF8 to 7F7FFFFE.
It covers the other places of this kind within two parts in 2^24 of the length: `normf` going over to infinity and to subnormal lengths, and `rnormf` going over to subnormal results.

With `-ftz=true` such numbers are zeros. There the place is 2^-126 (00800000): a component below it is 0, and `rnormf` goes from infinity to 7E800000. The sample notices that place when it is moved by a word; the nearest vectors are here as well.

`vectors.txt` has 42 vectors with a GB10's answers: `normf` and `rnormf` with subnormals kept, the two with `-ftz=true`, the number of components, and their words.
CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give the same words. The nearest on each side:

| Mode | Vector | `normf` | `rnormf` |
|---|---|---|---|
| subnormals kept | 00200000, 00000200 | 00200000 | 7F800000, infinity |
| | 00200000, 00000201 | 00200000 | 7F7FFFFE |
| `-ftz=true` | 007FFFFF | 00000000 | 7F800000, infinity |
| | 00800000 | 00800000 | 7E800000 |

The length has the same word in the first two, so 1 / `normf` is not `rnormf`.

```sh
python3 -IB tests/norm_edges/check.py            # this tree
python3 -IB tests/norm_edges/check.py PREFIX     # the include directory of an installed package
```

It needs g++ and the headers alone, and runs the replay as Debug and as Release in both modes. Three controls have to be refused in each: every expected word with its last bit turned, and `rnormf`
infinite for one word more or one word less.
