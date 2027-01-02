# powf and odd, even and other powers

`powf(-0, y)` is -0 for an odd y above 0 and -infinity for one below, and +0 or +infinity for each other y. The numbers of `float` from 2^23 on are all whole and from 2^24 on all even, so 2^24 - 1 is the largest
odd one. The same question decides the sign for -infinity and for negative numbers, and there a y with a fraction gives a NaN.

| x, y | `powf(x, y)` | |
|---|---|---|
| 80000000, 4B7FFFFF | 80000000 | -0 to 2^24 - 1, odd: -0 |
| 80000000, CB7FFFFF | FF800000 | to -(2^24 - 1): -infinity |
| 80000000, 4B7FFFFE | 00000000 | to 2^24 - 2, even: +0 |
| 80000000, 4B800000 | 00000000 | to 2^24, even |
| 80000000, 4AFFFFFF | 00000000 | to 2^23 - 0.5, not whole: +0 |
| BF800000, 4B7FFFFF | BF800000 | -1: -1 |
| BF800000, 4AFFFFFF | 7FFFFFFF | -1 to a power with a fraction |

`pairs.txt` has 658 pairs with a GB10's answers: the words of x and y, the answer with subnormals kept, the one with `-ftz=true`, and a mark. The x are both zeros, both infinities, -1 and its two neighbors. The y are 47
numbers of both signs: 0, a subnormal number, fractions, small whole numbers, those around 2^12 and 2^16, the last with a fraction, the first and last odd ones on both sides of 2^23 and below 2^24, larger ones, and infinity.
CUDA 13.0 (V13.0.88) and 13.5 (V13.5.79) gave the same words. `capture.cu` made them.

The mark is `exact` where both answers are x^y rounded once: 655 pairs, which can be checked without a GPU. It is `gb10` for the other three, all with a neighbor of -1.

The regular test, `tests/fast_math`, compares `powf` for 2^20 pairs. It has -0 to 116 odd powers, none above 4095, and passes with each odd power from 2^23 on taken as even.

```sh
python3 -IB tests/pow_parity/check.py            # this tree
python3 -IB tests/pow_parity/check.py PREFIX     # the include directory of an installed package
bash tests/pow_parity/installed.sh BUILD CONFIG  # installs the package of a build, moves it, and does the same with its headers
nvcc -std=c++17 -arch=sm_121a -ftz=false tests/pow_parity/capture.cu -o capture && ./capture < pairs   # on a GPU: x and y in each line
```

The check needs g++ and the headers alone, builds as Debug and as Release in both modes, and asks `powf`, `pow` and `std::pow` of two `float`. The controls are the expected words with the sign turned, and seven copies of the
header that take other powers for odd, among them none from 2^23 on, 2^24 - 1 as even, and a power with a fraction by its whole part. Each has to be refused for exactly the pairs that it changes.
