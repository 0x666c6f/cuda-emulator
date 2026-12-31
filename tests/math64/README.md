# The functions of `double`

[device_math64.h](../../emu/device_math64.h) has the `<math.h>` functions of FP64 numbers. nvcc makes a sequence of FP64 operations of each, and the last bits of a result hang on that sequence. A host's C library has another one: `sin`, `exp` or `pow` then differ from a GB10 in the last place for some of the operands.

## How they were found

nvcc 13.5 writes the operations of a function into PTX: `nvcc -ptx -arch=sm_121a`. [device_math64.cpp](../../emu/device_math64.cpp) has the same operations in the same order. Each rounds once, so a host gives the same bits. Three things are not plain FP64 arithmetic:

- **The starts of a reciprocal and of a reciprocal root** come from the unit for approximate FP32 functions, by the upper word of the number: [measured before](../../docs/PTX_APPROX.md)
- **`ex2.approx` and `lg2.approx`** of FP32 start `erf`, `tanh`, `cbrt` and `rcbrt`
- **NaNs:** a GB10 passes on one of its operands, by their order in the instruction, and `neg` and `abs` leave its sign alone

## What is compared

| Part of `check.py` | What it holds |
|---|---|
| `replay` | [functions.cu](functions.cu): 84 kernels, 65,536 sets of operands each, against the 84 digests of [gb10.txt](gb10.txt), 47,185,920 bytes |
| `names` | [names.cu](names.cu): which function a call takes by the types of its operands, `std::` names, and names of variables, against [what nvcc makes of the file](names.txt) |
| `names`, the second program | [classes.cu](classes.cu): `nan` of 29 strings, `copysign` of 14 numbers with each other, and `__isinf`, `__isnan`, `__finite` and `__signbit` of them, against [a GB10](classes.txt) |
| `faults` | Six changes of `device_math64.cpp`, one at a time. Each shows in the functions named with it |

The operands are special numbers against each other, neighbors of the places where a function changes its way, multiples of a half with a little beside them, numbers of all sizes and random words. Beyond the digests four more draws of 2²⁰ sets each were compared word by word, over 83 of the kernels. One word of 369,098,752 differed, the choice between three NaNs in `norm3d`.
It was corrected, sets with several NaNs came into the test, and two of the draws were made again, over all 84, without a difference.

`norm` and `rnorm` of a vector with nothing but NaNs give one of them. Which one goes with how `ptxas` laid the loop out, so the test takes any.

One GB10 (`sm_121a`, CUDA 13.5) gave the digests on 30 December 2026, twice the same. With a CUDA toolkit and a GB10, from this folder:

```sh
nvcc -O3 -std=c++17 -Xcompiler -ffp-contract=off -arch=sm_121a functions.cu -o functions
./functions all 1 16 words && python3 -IB check.py digests words     # the lines of gb10.txt
nvcc -O3 -std=c++17 -arch=sm_121a names.cu -o names && ./names       # names.txt
nvcc -O3 -std=c++17 -arch=sm_121a classes.cu -o classes && ./classes # classes.txt
```

Without `-ffp-contract=off` an Arm host fuses the arithmetic that makes the operands, and they are others.
