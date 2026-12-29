# Rounding with a direction, to nearest, conversions between numbers, and their bits

`rounding.h`, and 26 functions of other headers, against two things that share nothing with them:

| What | Inputs of each of the 138 functions | Where |
|---|---:|---|
| the answers of a GB10, by nvcc's own functions | 16,384 | `golden.txt`, a SHA-256 for each function |
| the rule of IEEE 754 with exact fractions: one rounding of the exact answer | 3,277 | `rules.py` |

The inputs are 64 edges of FP32 and 64 of FP64 against each other, then random words, numbers whose sums cancel, numbers of the size of the integers, and `x * y + z` with `z` beside the product.
The 26 are 15 that the engine's kernels use: `__fadd_rn`, `__fsub_rn`, `__fmul_rn`, `__fdiv_rn`, `__fmaf_rn`, `__fsqrt_rn`, `__dadd_rn`, `__dsub_rn`, `__dmul_rn`, `__ddiv_rn`, `__float2half_rn`, `__half2float`, `__popc`, `__clz` and `__byte_perm`;
`__float2int_rn`; and ten for the bits of a number: `__int_as_float`, `__uint_as_float`, `__float_as_int`, `__float_as_uint`, `__saturatef`, `__longlong_as_double`, `__double_as_longlong`, `__double2hiint`, `__double2loint`, `__hiloint2double`.
Each function but API 1's `__fadd_rn`, `__fmul_rn`, `__fmaf_rn`, `__float2half_rn` and `__float2int_rn` also gives the same answers while the host rounds up, down or toward zero. For an FP32 NaN, and for a NaN out of numbers, the rules only ask for a NaN; the digests hold its bits.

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

For the functions of bits one FP64 input in eight is a NaN of any kind, signaling ones too. `device.cu` loads and stores numbers as they are in memory, so none of these functions is on the way of another.
`__float2int_rn`, `__saturatef` and the four casts of FP32 were also compared for all 2³² words, once and not in CTest: all equal.

The digests are of one GPU and one toolkit, and say nothing about speed.
