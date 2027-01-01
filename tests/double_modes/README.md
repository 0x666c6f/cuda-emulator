# FP64 operations with a runtime rounding mode

Include `rounding.h` for the CUDA 13.5 names below, outside API 1. The enum
is shared with the small floating-point headers. Valid modes are
`cudaRoundNearest`, `cudaRoundZero`, `cudaRoundPosInf` and `cudaRoundMinInf`.

| Calls | Default |
| --- | --- |
| `dadd`, `dmul`, `dsub` | nearest even |
| `fma` with a fourth argument | mode required |
| `double2int`, `double2uint`, `double2ll`, `double2ull` | toward zero |
| `ll2double`, `ull2double` | nearest even |
| `int2double`, `uint2double`, `float2double` | nearest even, exact for every finite input |

The implementation dispatches to the integer arithmetic in `rounding.h`.
FP32 NaNs retain their sign and payload on widening, with the quiet bit set.
For FP64 NaN selection and integer conversion outside the representable range
see the [rounding tests](../rounding/README.md).

Run `ctest --test-dir build -R '^double_modes$' --output-on-failure` after
building the `double_modes` target. Each row has 52 explicit calls followed
by 12 calls with defaults, in the order of `inputs.h`. The first 4,096 rows
cover every pair of 64 signed edges. CTest compares these 262,144 raw words
to `edges.xz` after decompression, and the SHA-256 of all 4,194,304 words
to the GB10 measurement. It also checks 37,120 results against an independent
fraction reference. All outputs are little-endian 64-bit words. 32-bit
integer outputs occupy the low bits with the high bits cleared.

`double_modes_device_math` builds the same calls after `device_math.h`, which
makes `fma` a macro for CUDA's math functions, and checks the same 4,194,304
GB10 words. Without its four-argument overload that file does not compile.
Ignoring the mode changes 79,357 words in the three directed fma columns.

To reproduce the measurement with CUDA 13.5 on a single GB10 and compare
every word, use a fresh output directory and run from the repository root

```sh
nvcc -std=c++17 -O3 -arch=sm_121a -Xcompiler=-ffp-contract=off tests/double_modes/device.cu -o build/measure
gpuq run --class gate --owner "$USER" --name cuda-double-modes -- sh -ec 'set -C
build/measure > build/gb10.bin'
build/double_modes > build/cpu.bin
cmp build/cpu.bin build/gb10.bin
g++ -std=c++17 -O3 -fopenmp -ffp-contract=off -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init -Iemu -Iemu/include tests/double_modes/domain.cpp build/libcuda_emulator_sim.a -pthread -o build/domain
build/domain
```

The device run and the manual CPU test each checked all 2^32 inputs of
each of the three exact widenings against the same bit construction. Each
reported zero differences. The other functions are sampled, including
cancellation, overflow, subnormals, infinities and multiple NaN operands.
