# jnf where its recurrence is scaled

For |x| up to about the order, `jnf` goes down from a higher order. When a value on the way is over 1e15 (58635FA9), it and the sums so far are multiplied by 1e-15. Each product rounds, so an answer
can depend on whether a value beside 1e15 was scaled.

The sample of [`device_math_*`](../device_math/README.md) does not show that place when it moves by 64 words. In all its 2^23 pairs no answer changes when it moves by one word.

`pairs.txt` has 60 pairs with a GB10's `jnf`: the order, the word of x, the answer with subnormals kept and the one with `-ftz=true`. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give the same words.
55 of them were searched for: a value on the way is 1e15, or at most one word below or two above. The other five are from the pairs of `device_math_*`.

| Value on the way | Pair | `jnf` |
|---|---|---|
| 1e15, not scaled | 139, 430B7505 | 3DBEFEE5 |
| the next word, scaled | 6, BFF0CEC8 | 3A5E0CE2 |

```sh
python3 -IB tests/jn_rescale/check.py            # this tree
python3 -IB tests/jn_rescale/check.py PREFIX     # the include directory of an installed package
```

It needs g++ and the headers alone, and builds as Debug and as Release in both modes. The controls are the expected words with the last bit turned, and a copy of the header with the limit one word
lower or higher. With the lower one 9 of the 60 pairs are refused, with the higher one 25.
