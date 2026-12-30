# The toolkit's small headers by their names

Source for CUDA includes more than `cuda_runtime.h`: `math_constants.h`, `builtin_types.h`, `sm_30_intrinsics.h`, `crt/sm_90_rt.h`. Here each of these names gives what the emulator has of it. [uses.cu](uses.cu) has one use of each, and nvcc compiles the same file.

| Part of `check.py` | What it holds |
|---|---|
| `replay` | The output of a GB10 in [gb10.txt](gb10.txt), 488 lines: the uses, the 95 numbers of `math_constants.h`, the values of `library_types.h`, `min` and `max` of 14 pairs of types and of 400 pairs of FP32 and FP64 numbers with zeros, infinities and NaNs, and `__nv_aligned_device_malloc` |
| `alone` | 34 headers, each as the only one of a file, with its use and without a warning |
| `faults` | Five changes, one at a time: a NaN taken before a number, an `int` that keeps its sign beside an `unsigned int`, zeros without an order, a constant with a digit less, a wrong type of elements. Each shows in its line |

One GB10 (`sm_121a`, CUDA 13.5) gave the lines on 30 December 2026, twice the same. An FP32 NaN beside an FP64 NaN is left out: which of the two comes out is up to `ptxas`. From this folder:

```sh
nvcc -O3 -std=c++17 -arch=sm_121a uses.cu -o uses && ./uses > gb10.txt
```
