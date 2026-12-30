# powf and __powf beside their switches

The sample of `several_math_*` and `fast_math_*` ([fast_math](../fast_math/README.md)) covers the special values of `powf`, but not two constants:

| Function | Constant | What the sample passes |
|---|---|---|
| `powf` | 3F3504F3, the square root of 1/2: the mantissa of x goes from there to twice as much before the logarithm | each move tried, by up to 4,096 words either way |
| `__powf` | C2FC0000, -126: below it `ex2.approx.f32` is the square of the half, with subnormals kept | moves towards zero by 4 to 256 words |

`pairs.txt` has 46 pairs on both sides of them with a GB10's answers, with subnormals kept and with `-ftz=true`. CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) give the same words. A move that these pairs do not show
is one word down at 3F3504F3, or one or two words towards zero at -126: no pair was found for which it changes an answer.
With `-ftz=true` `__powf` has one way alone, so its constant changes nothing there.
The control turns the last bit of each expected word and requires that each is refused.

`powif` multiplies and has no such constant.
