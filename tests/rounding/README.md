# Rounding with a direction, to nearest, and conversions between numbers

`rounding.h`, and 15 functions of other headers that the engine's kernels use, against two things that share nothing with them:

| What | Inputs of each of the 127 functions | Where |
|---|---:|---|
| the answers of a GB10, by nvcc's own functions | 16,384 | `golden.txt`, a SHA-256 for each function |
| the rule of IEEE 754 with exact fractions: one rounding of the exact answer | 3,277 | `rules.py` |

The inputs are 64 edges of FP32 and 64 of FP64 against each other, then random words, numbers whose sums cancel, numbers of the size of the integers, and `x * y + z` with `z` beside the product.
The 15 are `__fadd_rn`, `__fsub_rn`, `__fmul_rn`, `__fdiv_rn`, `__fmaf_rn`, `__fsqrt_rn`, `__dadd_rn`, `__dsub_rn`, `__dmul_rn`, `__ddiv_rn`, `__float2half_rn`, `__half2float`, `__popc`, `__clz` and `__byte_perm`.
Each function but API 1's `__fadd_rn`, `__fmul_rn`, `__fmaf_rn` and `__float2half_rn` also gives the same answers while the host rounds up, down or toward zero. For an FP32 NaN, and for a NaN out of numbers, the rules only ask for a NaN; the digests hold its bits.

Which FP64 NaN comes out is no rule of IEEE 754. It is what the GB10 gave, and is written in `rules.py` as `ORDER`. PTX has the integers that a NaN becomes. Inputs from 16,384 on have more NaNs, for the wide comparison below.

```sh
cmake -S . -B build && cmake --build build --target rounding_functions
ctest --test-dir build -R '^rounding_functions$' --output-on-failure --no-tests=error
```

With a CUDA toolkit and a GPU, `gpu` compares every answer and names the first ones that differ:

```sh
nvcc -std=c++17 -O3 -arch=sm_121 -c tests/rounding/device.cu -o device.o
g++ -std=c++17 -O2 -DWITH_DEVICE -Iemu -Iemu/include -c tests/rounding/check.cpp -o check.o
nvcc -std=c++17 -arch=sm_121 device.o check.o emu/cuda_emu.cpp emu/api.cpp -Iemu -Iemu/include -o gpu
./gpu 0 16384 > answers && python3 -IB tests/rounding/check.py --freeze answers > tests/rounding/golden.txt
./gpu 1000000 4000000 > /dev/null
```

The digests are of one GPU and one toolkit, and say nothing about speed.
