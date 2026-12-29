# The atomic functions

`emu/atomics.h` has the 109 atomic functions of CUDA's headers on integers, `float` and `double`. The [scope page](../../docs/CUDA_SCOPE.md#opt-in-atomic-functions) lists them. They are held to three things:

| What | How much | Where |
|---|---:|---|
| the answers of a GB10, by nvcc's own functions | 16,384 inputs of each, in global and in shared memory | `golden.txt`, a SHA-256 for each |
| CUDA's documented rules, written again with Python's numbers | 3,277 of these inputs | `check.py` |
| the race check | 557 cases at `-O0` and `-O3` | `races.cpp` |

An answer is the word that the function gives and all 8 bytes at the word's place behind it. The inputs are 44 edges against each other: zeros, the least and largest integers, subnormal numbers, infinities and NaNs. Then come random words, some near each other,
small, or with sums that cancel or are subnormal.

In `races.cpp` each function runs on all lanes of a block, in two blocks, against a plain read, against a plain write, and behind a barrier. A function ending in `_block` is a race in two blocks and no other is. An `atomicCAS` that finds another value is a read.

`python3 -IB tests/atomics/falsify.py` builds seventeen copies of the emulator with one fault each, and each is found by the functions or cases meant for it. CTest does not run it.

On 29 December 2026 one GB10 (`sm_121`, CUDA 13.5) gave these answers. They showed that global and shared memory do not add `float` and `double` in the same way, which CUDA's guide does not say. An atomic of a kernel that sums very small numbers can so have another
result in global memory than a plain addition.

With a CUDA toolkit and a GPU, `gpu` compares every answer and names the first ones that differ. The first run writes the answers again, the second takes other inputs:

```sh
nvcc -std=c++17 -O3 -arch=sm_121 -c tests/atomics/device.cu -o device.o
g++ -std=c++17 -O2 -DWITH_DEVICE -ffp-contract=off -Iemu -Iemu/include -c tests/atomics/check.cpp -o check.o
nvcc -std=c++17 -arch=sm_121 device.o check.o emu/cuda_emu.cpp emu/api.cpp -Iemu -Iemu/include -o gpu
./gpu 0 16384 > answers && python3 -IB tests/atomics/check.py --freeze answers > tests/atomics/golden.txt
./gpu 1000000 2000000 > /dev/null
```
