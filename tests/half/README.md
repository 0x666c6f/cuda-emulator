# FP16 numbers and pairs

`half.h` against two things that share nothing with it. **The first is not recorded yet**, and no answer of a GPU has been compared:

| What | Inputs of each of the 171 functions | Where |
|---|---:|---|
| the answers of a GB10, by CUDA's own functions | 65,536 | `golden.txt`, a SHA-256 for each function |
| the rules of IEEE 754 and PTX on Python's integers, with no rounding before the last | 5,042 | `rules.py` |

The first operand takes every FP16 in the 65,536 inputs, so a function of one number is there whole. The others are edges, random words, numbers whose sums cancel, and `a * b + c` with `c` beside the product.
FP32 and FP64 are of the size of FP16, many of them at or beside the middle of two. Each function also gives the same answers while the host rounds up, down or toward zero, but for
the five that are API 1's `__float2half_rn`. The operators are compared with the functions behind them.

```sh
cmake -S . -B build && cmake --build build --target half_functions
ctest --test-dir build -R '^half_functions$' --output-on-failure --no-tests=error
```

With a CUDA toolkit and a GPU, `gpu` compares every answer and names the first ones that differ:

```sh
nvcc -std=c++17 -O3 -arch=sm_121 -c tests/half/device.cu -o device.o
g++ -std=c++17 -O2 -DWITH_DEVICE -Iemu -Iemu/include -c tests/half/check.cpp -o check.o
nvcc -std=c++17 -arch=sm_121 device.o check.o emu/cuda_emu.cpp emu/api.cpp -Iemu -Iemu/include -o gpu
./gpu 0 65536 > answers && python3 -IB tests/half/check.py --freeze answers > tests/half/golden.txt
./gpu 1000000 2000000 > /dev/null
```

The digests will be of one GPU and one toolkit, and will say nothing about speed.
