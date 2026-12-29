# FP16 and BF16 numbers and pairs

`half.h` and `include/cuda_bf16.h` against two things that share nothing with it:

| What | Inputs of each of the 199 functions of a type | Where |
|---|---:|---|
| the answers of a GB10, by CUDA's own functions | 65,536 | `golden_half.txt` and `golden_bf16.txt`, a SHA-256 for each function |
| the rules of IEEE 754 and PTX on Python's integers, with no rounding before the last | 5,085 | `rules.py` |

`half_functions` and `bf16_functions` are the same program, compiled for the two types. The first operand takes every word of 16 bits in the 65,536 inputs, so a function of one number is there whole. The rules see every 13th of them and those around zero, one, infinity and the largest word. The others are edges, random words, numbers whose sums cancel, and `a * b + c` with `c` beside the product.
FP32 and FP64 are of the size of the type, many of them at or beside the middle of two. Each function also gives the same answers while the host rounds up, down or toward zero, but for
the five of FP16 that are API 1's `__float2half_rn`. The operators are compared with the functions behind them.

```sh
cmake -S . -B build && cmake --build build --target half_functions bf16_functions
ctest --test-dir build -R '^(half|bf16)_functions$' --output-on-failure --no-tests=error
```

With a CUDA toolkit and a GPU, `gpu` compares every answer and names the first ones that differ. For BF16, add `-DTEST_BF16` to the first two lines and write `golden_bf16.txt`:

```sh
nvcc -std=c++17 -O3 -arch=sm_121 -c tests/half/device.cu -o device.o
g++ -std=c++17 -O2 -DWITH_DEVICE -Iemu -Iemu/include -c tests/half/check.cpp -o check.o
nvcc -std=c++17 -arch=sm_121 device.o check.o emu/cuda_emu.cpp emu/api.cpp -Iemu -Iemu/include -o gpu
./gpu 0 65536 > answers && python3 -IB tests/half/check.py --freeze answers > tests/half/golden_half.txt
./gpu 1000000 2000000 > /dev/null
```

`hexp`, `hsin` and the others that no rule of IEEE 754 settles are the exact answer rounded once on a GB10, for all 65,536 numbers of each type. `rules.py` has them from Python's decimals of 110 digits.

Every quotient of two numbers was compared as well, 2³² of each type by `__hdiv` and by `__h2div` in both halves, once on that GB10 and not in CTest: all equal.

The digests are of one GPU and one toolkit, and say nothing about speed.

The GB10 corrected one thing that no rule of IEEE 754 settles. A NaN comes out as 0x7fff, but `__double2half` and `__double2bfloat16` keep the sign and the first bits of an FP64 NaN and make it quiet,
and BF16 to FP32 only moves the 16 bits, so that a signaling NaN stays one. `rules.py` has both. FP64 NaNs are few among the 65,536 inputs, 5 for each type; the wide run has more.
