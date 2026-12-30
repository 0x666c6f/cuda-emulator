# Asynchronous copies and barriers in shared memory

`kernels.h` uses `cuda_pipeline.h` and `cuda_awbarrier.h`. nvcc compiles it for a GPU with the toolkit's headers, and the host compiler for the emulator with those of `emu/include`. The [scope page](../../docs/CUDA_SCOPE.md#asynchronous-copies-and-barriers-in-shared-memory) says what is supported.

| Kernel | What it does |
|---|---|
| `states` | 4,096 drawn programs of up to 24 steps at one barrier: arrivals, threads that drop out, all five waits, tracked copies, counts from 1 to 1,048,575 |
| `copies`, `copies80` | each size with each number of bytes filled with zero, by `__pipeline_memcpy_async` and by the names of `sm_80_rt.h` |
| `objects`, `batches` | the class `pipeline`: objects of 4 to 48 bytes, segments, four batches in flight |
| `exchange` | one warp fills two buffers in turn and 96 threads read them, once for each way to wait. One thread leaves half way |
| `spaces` | in which memory eight addresses are, and whether the clock goes up |

`golden.txt` has a SHA-256 of what a GB10 gave for each. `check.py` compares it in six orders of the warps, with the race check and without. `states` runs only without, as one thread of a block has no race. Of the 64 bits of a barrier's state the lower 43 are left out: a GB10 leaves there what a register had before.

`races.cpp` has 268 cases at `-O0` and `-O3`: what PTX leaves undefined, waits that never end, and what is a race and what is not, in four orders of the warps.

`python3 -IB tests/async_pipeline/falsify.py` builds nineteen copies of the emulator with one fault each, and each is found by the kernels or cases meant for it. CTest does not run it.

The answers are of one GB10 (`sm_121`, CUDA 13.5) on 29 December 2026, the same in two runs. With a CUDA toolkit and a GPU:

```sh
nvcc -std=c++17 -O3 -arch=sm_121 tests/async_pipeline/device.cu -o gpu && ./gpu > answers
python3 -IB tests/async_pipeline/check.py --freeze answers > tests/async_pipeline/golden.txt
```

This says nothing about the time a copy or a wait takes, or about the order in which a device does them.
