# The integer functions

`integer.h` against two things that share nothing with it:

| What | Inputs of each of the 150 calls | Where |
|---|---:|---|
| the answers of a GB10, by nvcc's own functions | 16,384 | `golden.txt`, a SHA-256 for each function |
| CUDA's documented rules, written again with Python's integers | 1,536 | `check.py` |

The inputs are edges of 8, 16, 24, 32 and 64 bits against each other, then random words, some with few bits or with near parts. `calls.h` has each call once, for the emulator and for the GPU.
Another call has a base of 32 for `__fns`, and stops.

```sh
cmake -S . -B build && cmake --build build --target integer_functions
ctest --test-dir build -R 'integer_' --output-on-failure --no-tests=error
```

On 29 December 2026 one GB10 (`sm_121`, nvcc 13.0.88) gave the same answers as the emulator for these 16,384 inputs and for 8,000,000 others of each call: 1,202,457,600 answers, 0 different.

With a CUDA toolkit and a GPU, `gpu` compares every answer and names the first one that differs. The first run writes the answers again, the second takes other inputs:

```sh
nvcc -std=c++17 -O3 -arch=sm_121 -c tests/integer/device.cu -o device.o
g++ -std=c++17 -O2 -DWITH_DEVICE -Iemu -Iemu/include -c tests/integer/check.cpp -o check.o
nvcc -std=c++17 -arch=sm_121 device.o check.o emu/cuda_emu.cpp emu/api.cpp -Iemu -Iemu/include -o gpu
./gpu 0 16384 > answers && python3 -IB tests/integer/check.py --freeze answers > tests/integer/golden.txt
./gpu 1000000 8000000 > /dev/null
```

The digests are of one GPU and one toolkit, and say nothing about speed.
