# The functions of `_Float128`

[crt/device_fp128_functions.h](../../emu/include/crt/device_fp128_functions.h) has CUDA's 46 functions of 128-bit numbers. A GB10 has no instructions for such numbers: nvcc makes each function of operations on whole numbers and on `double`.

## How they were found

- **Sums, products, quotients, `fma` and `sqrt`** are rounded once from the exact value. [device_fp128.cpp](../../emu/device_fp128.cpp) computes them so, with whole numbers. Which NaN comes out was measured: the one with the larger fraction, and of equal ones the positive one
- **The others** are sequences of FP64 operations on numbers of three doubles. The PTX of `nvcc -ptx -arch=sm_121a` names a table `Sleef_rempitabqp`, and all coefficients of [SLEEF's quad functions](https://github.com/shibatch/sleef/blob/master/src/quad/sleefsimdqp.c) are in it. So the steps were taken from that source, which is under the Boost Software License, and compared with the PTX
- **The table** has 16,684 numbers for operands from 2²⁸ on. Each that can be used is a window of 45 bits of 1 / (2π), so the 16,640 bits are here instead

## What is compared

| Part of `check.py` | What it holds |
|---|---|
| `replay` | [functions.cu](functions.cu): 65 kernels, 65,536 sets of operands each, against the 65 digests of [gb10.txt](gb10.txt), 70,254,592 bytes. 46 are the functions and 19 the operators and conversions |
| `types` | [types.cu](types.cu): the types of the results, and on x86-64 the same for `__float128` |
| `faults` | Eight changes of `device_fp128.cpp`, one at a time. Each shows in the functions named with it |

The operands are zeros, infinities, NaNs and the ends of the format each with each, neighbors of the places where a function changes its way, whole numbers and halves with a little beside them, numbers of all sizes, products that a third operand all but takes away, powers whose rest is about half of the last place, and random words.
For the operators 1 stands for a NaN, and for a number that does not fit, since a host has other bits there.

Beyond the digests, draws of 2²⁰ sets for each kernel were compared word by word. The first two had four differing words in `pow`, of which two were looked at and were ties, and a later one had one NaN of `fma`. Both were corrected, such operands came into the test, and two new draws had no difference.

One GB10 (`sm_121a`, CUDA 13.5) gave the digests on 30 December 2026, twice the same. With a CUDA toolkit, GCC 13.1 or newer and a GB10, from this folder:

```sh
nvcc -O3 -std=c++17 -arch=sm_121a functions.cu -o functions
./functions all 1 16 words && python3 -IB check.py digests words   # the lines of gb10.txt
nvcc -O3 -std=c++17 -arch=sm_121a types.cu -o types && ./types
```
