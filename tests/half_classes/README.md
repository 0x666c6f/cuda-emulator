# FP16 and BF16 as CUDA's classes

With `CUDA_EMU_ENABLE_HALF_CLASSES`, `half`, `half2`, `__nv_bfloat16` and `__nv_bfloat162` have every constructor, conversion and assignment of CUDA 13.5, so that a kernel can write
`half x = 0.5f`, `float(x)` or `x = 3`. `calls.h` has 53 cases for each type, and the same text is compiled against the emulator in `check.cpp` and by nvcc in `device.cu`.

`golden_half.txt` and `golden_bf16.txt` have a SHA-256 of the answers of a GB10 for each case. The 65,536 inputs are those of [tests/half](../half/README.md), with every word of 16 bits, so
each conversion from one of these types is there whole. That test also runs with the classes, as `half_functions_classes` and `bf16_functions_classes`: all 199 functions of a type give the same answers.

The GB10 settled one thing: FP16 made from a BF16 NaN is 0x7fff, without the sign and the other bits, and so is BF16 made from an FP16 NaN.

`half_classes_switches` shows that nothing changes without the switch, that `half + float` is ambiguous as it is for nvcc, that neither type turns into the other unless asked by name, and that five
faults each change only the cases that they should.

```sh
cmake -S . -B build && cmake --build build --target half_classes bf16_classes
ctest --test-dir build -R '_classes' --output-on-failure --no-tests=error
```

With a CUDA toolkit and a GPU; for BF16 add `-DTEST_BF16` and write `golden_bf16.txt`:

```sh
nvcc -std=c++17 -O3 -fmad=false -arch=sm_121a tests/half_classes/device.cu -o gpu
./gpu > answers && python3 -IB tests/half_classes/check.py --freeze answers > tests/half_classes/golden_half.txt
```

`-fmad=false` matters for the case `steps` alone, a loop with a product and a sum. By default nvcc makes one rounding of the two, also behind these operators, and 4,370 of the 65,536 answers for FP16 are then
other ones. The emulator rounds twice.
