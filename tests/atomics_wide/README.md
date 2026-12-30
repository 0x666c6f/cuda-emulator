# Atomics on 16-bit numbers, vectors and 128 bits

The rest of CUDA's atomic functions: `atomicAdd` on `half`, `half2`, `__nv_bfloat16`, `__nv_bfloat162`, `float2` and `float4`, and `atomicExch` and `atomicCAS` on types of 128 bits. The [scope page](../../docs/CUDA_SCOPE.md#opt-in-atomic-functions) says what they do.

- `golden.txt` has a SHA-256 of what one GB10 (`sm_121`, the same with CUDA 13.0 and 13.5) gave on 29 December 2026 for 16,384 inputs of each function and memory: edges of both formats and of `float` against each other, subnormal numbers, NaNs, near numbers of the other sign, and random ones.
  On 4,000,000 other inputs of each, no answer of the emulator differed from the GPU's.
- `races.cpp` has 122 cases at `-O0` and `-O3`, also for the loads and stores with a cache hint.
- `python3 -IB tests/atomics_wide/falsify.py` builds eleven copies of the emulator with one fault each, and each is found by the functions or cases meant for it. CTest does not run it.

`cluster.h` runs these functions, and with `NARROW` those of [../atomics](../atomics/README.md), on the shared memory of the block and on that of the other block of its cluster. On the GB10 the answers were the same, 16,384 of each function, but for the pairs: 16,214 for `half2` and 16,362 for
`__nv_bfloat162` were others, and each of these is the sum of the two words as 32-bit integers. The emulator stops there. This is what one GB10 did with the code that nvcc 13.0 and 13.5 make of `atomicAdd`.

With a CUDA toolkit and a GPU. The first run writes the answers again, the second takes other inputs and compares them:

```sh
nvcc -std=c++17 -O3 -arch=sm_121 -c tests/atomics_wide/device.cu -o device.o
g++ -std=c++17 -O2 -U_FORTIFY_SOURCE -DWITH_DEVICE -ffp-contract=off -Iemu -Iemu/include -c tests/atomics_wide/check.cpp -o check.o
nvcc -std=c++17 -arch=sm_121 device.o check.o emu/cuda_emu.cpp emu/api.cpp -Iemu -Iemu/include -o gpu
./gpu 0 16384 > answers && python3 -IB tests/atomics_wide/check.py --freeze answers > tests/atomics_wide/golden.txt
./gpu 1000192 4000000 > /dev/null
nvcc -std=c++17 -O3 -arch=sm_121 tests/cache_hints/device.cu -o hints && ./hints
nvcc -std=c++17 -O3 -arch=sm_121a tests/atomics_wide/cluster.cu -o other && ./other
nvcc -std=c++17 -O3 -arch=sm_121a -DNARROW tests/atomics_wide/cluster.cu -o other && ./other
```
