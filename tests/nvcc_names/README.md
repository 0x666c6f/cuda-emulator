# Source as nvcc takes it

`-include nvcc.h` puts [nvcc.h](../../emu/nvcc.h) before a `.cu` file, as nvcc does with its own `cuda_runtime.h`. These tests check what the file then sees.

| Test | What it checks |
|---|---|
| `nvcc_names` | The 1,001 declarations in [declarations.txt](declarations.txt), of 700 names, are there with CUDA's exact types, behind no header but CUDA's own. They are those of the CUDA 13.5 headers that the emulator has, without operators and templates, and without the 11 fast math names that glibc declares too. A wrong type is noticed. The FP16 names are there only with `cuda_fp16.h`. Each `#define` and `#include` of `nvcc.h` is needed: without it a declaration or `kernel.cu` is lost. Behind a header that is itself wrong a declaration is INCONCLUSIVE: counted apart, neither there nor absent, and the test fails |
| `nvcc_kernel` | [kernel.cu](kernel.cu) names nothing of the emulator. g++ and nvcc compile the same file, and its 98 results for 4,096 threads have the digests of a GB10 in [golden.txt](golden.txt). Three faults in the header are found. The same with `CUDA_EMU_ENABLE_HALF_CLASSES`, whose pairs are not trivially copyable, as in CUDA: [pairs.cu](pairs.cu) loads and shuffles all four types |

[elsewhere.txt](elsewhere.txt) has more declarations that `nvcc_names` checks in the same way. They are not in `kernel.cu` or [gb10_replay](../gb10_replay/README.md), as other tests hold their answers to a GB10:

| Declarations | Test |
|---|---|
| the questions in which memory an address is, the conversions back, and `syncthreads_count`, `_and` and `_or` | [address_back](../address_back/README.md), [async_pipeline](../async_pipeline/README.md) |
| the questions and conversions of constant memory and `__grid_constant__` parameters | [constant_address](../constant_address/README.md) |
| `atomicAdd` on FP16, BF16 | [atomics_wide](../atomics_wide/README.md) |
| the nine loads and stores with a cache hint, on 34 types | [cache_hints](../cache_hints/device.cu) |
| `__uni_sync` | [partial_votes](../partial_votes/README.md) |
| `__barrier_sync`, `__barrier_sync_count` | [named_barriers](../named_barriers/README.md) |

The inputs are every pair of 24 words with special numbers of all formats, then words of a fixed sequence. 52 of the results are the four shuffles of 13 types.

```sh
ctest --test-dir build -R '^nvcc_' --output-on-failure --no-tests=error
```

To take the answers of a device again, with CUDA 13.5 and a GB10:

```sh
nvcc -arch=sm_121 -std=c++17 -O3 tests/nvcc_names/device.cu -o device && ./device > answers.bin
python3 -IB tests/nvcc_names/check.py golden answers.bin
```

`check.py write CXX CENSUS` renews `declarations.txt` from a list of the declarations in CUDA's headers: a JSON list of `[name, "", header, result, arguments, ""]`.

**Found on the way:** nvcc fuses `h * i + h` on `half` into one rounding, as it does by default for all types. Here each operator rounds. For the inputs of the test 394 of 4,096 results differed, and `__hfma(h, i, h)` gave all of them.
So the kernel has products and sums apart.
