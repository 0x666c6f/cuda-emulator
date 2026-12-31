# ynf at large orders

`ynf(n, x)` counts up from orders 0 and 1. Two things happen only when n is large, and `tests/device_math` ends at order 2,000:

- For each x there is an order from which the answer is -infinity. Two orders on, infinity minus infinity gives a NaN on the way, and CUDA returns -infinity for it.
- From 2^24 + 1 on a float has no longer each order. CUDA converts each whole number by itself, so that the count goes on. One that is kept in FP32 stays at 2^24.

`points.txt` has the order, the word of x, and a GB10's answer for `sm_121a`: the same for CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79), with and without `-ftz=true`.

| x | The last finite answer | The first -infinity |
|---|---|---|
| 42C80000 (100) | order 201: FF7A6F26 | order 202 |
| 447A0000 (1,000) | order 1,213: FF1D4DC1 | order 1,214 |
| 49742400 (1,000,000) | order 1,002,157: FF7231EF | order 1,002,158 |
| 4B800000 (2^24) | order 16,782,776: FF7D9A10 | order 16,782,777 |

The other rows are the orders 2^24 + 1 to 2^24 + 4 and 20,000,001, the last one also with a negative x, which gives 7FFFFFFF.

```sh
python3 -IB tests/yn_large_order/check.py            # this tree
python3 -IB tests/yn_large_order/check.py PREFIX     # the include directory of an installed package
bash tests/yn_large_order/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
```

It needs g++ and the headers alone, and asks `ynf`, `yn` and the function of 13.5. An answer takes as many steps as the order, so the Debug builds stay below 2^24. The controls are each expected word with its last bit turned, and headers that count the order in FP32,
give the NaN, or have the first -infinity one order late. Each is refused for exactly the answers that it changes: 21, 12 and 12 of 66.
