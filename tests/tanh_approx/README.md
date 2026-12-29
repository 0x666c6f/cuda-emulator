# `tanh.approx.f16` and `tanh.approx.bf16`

All 65,536 words of each type, from one GB10, against `htanh_approx` of `half.h` and `cuda_bf16.h`. `words.txt` has a SHA-256 of them and, with the nearest number beside it, every word where something happens: zeros, subnormals,
both ends of the range that is cut, one, infinities, NaNs, and the numbers whose answer is a place beside the cut.

| | FP16 | BF16 |
|---|---:|---:|
| the nearest number | 48,754 | 63,196 |
| the cut toward zero, one place below the nearest | 14,720 | 2,084 |
| one place below the cut, as tanh is just above a number of the type | 16 | 2 |
| NaN, always 7fff | 2,046 | 254 |

Zero, infinity and the sign are exact. Below 0x1c08 (FP16) and 0x3b81 (BF16) the input comes back; from 8 on the answer is 1. In between 32 FP16 words are a place above the cut, where tanh is just below
a number of the type; that number is also the nearest.

`check.py` works tanh out from decimals of 40 digits and takes nothing from the header or the host's library. It then turns one bit in a listed word and in another one, and both have to be noticed.

```sh
ctest --test-dir build -R '^tanh_approx$' --output-on-failure --no-tests=error
```

One GPU and one toolkit; nothing here is about speed or `tanh.approx.f32`. For `h2tanh_approx` (`tanh.approx.f16x2`, `.bf16x2`) the same GB10 gave in each half
what the number alone gives, for every word in either half beside three words of the other: 196,608 pairs of each type.
