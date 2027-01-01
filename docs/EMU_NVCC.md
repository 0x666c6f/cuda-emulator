# Building unchanged CUDA projects

[tools/emu_nvcc.py](../tools/emu_nvcc.py) takes the command line of `nvcc` and builds for the emulator, so a project keeps its sources and its Makefile:

```
cmake -S . -B build && cmake --build build --target cuda_emulator_sim
make NVCC="python3 $EMULATOR/tools/emu_nvcc.py"
```

| Variable | Meaning |
|---|---|
| `CXX` | the host's compiler, `g++` if it is not there |
| `CUDA_EMULATOR_LIBRARY` | `libcuda_emulator_sim.a`, if it is not in `build/` |
| `CUDA_EMULATOR_CCCL` | `include/cccl` of a CUDA toolkit, for sources with Thrust, CUB or libcu++ |
| `CUDA_EMULATOR_NVTX` | a folder with `nvtx3/`, such as `c/include` of [NVTX](https://github.com/NVIDIA/NVTX). Without it the one beside the `include/cccl` or the `nvcc` above. No tool listens to its marks here |
| `CUDA_EMULATOR_NVCC` | the `nvcc` of a CUDA toolkit, for [modules](PTX_MODULES.md) that a program loads, and for NVRTC |
| `CUDA_EMULATOR_DEVICE_CODE` | `nvcc`: [the kernels are the PTX of that nvcc](NVCC_OBJECTS.md), with its roundings and all its options for numbers |

**What it does with a `.cu` file:** the preprocessor with the emulator's headers in front, then the passes for [launches](LAUNCH_SYNTAX.md) and [inline PTX](INLINE_PTX.md), then the compiler. Other sources go to `g++` as they are, with the emulator's `cuda_runtime.h`. The link adds the library and the addresses of `extern __shared__` arrays. A project that names headers of CCCL gets [them](CCCL.md) as device code.

**The functions of `<math.h>`** have the bits of a GB10, for `float` and `double`. Host code gets those of the host's library, as with nvcc, also inside a `__host__ __device__` function.

**Products and sums:** nvcc fuses `a * b + c` into one rounding unless it gets `-fmad=false`. Here each rounds by itself, and the tool says so once if that option is missing. Give it on both sides and the bits agree. `fma()` is one rounding on both.

**Refused, with a message and no output:**
- `-use_fast_math`, `-ftz=true`, `-prec-div=false`, `-prec-sqrt=false`: they change the numbers of a kernel
- `-ptx`, `-cubin` and `-fatbin` without the nvcc of a toolkit, which [makes PTX for them](PTX_MODULES.md), and `-ltoir`, `-optix-ir`: there is no device code
- `-dryrun`: `-v` shows the commands
- options that nvcc 13.5 does not have

**Taken and without a meaning here:** `-arch`, `-gencode`, `-Xptxas`, `-rdc`, `-maxrregcount` and their like. The device is one GB10. `-lcudart` is the emulator. Other libraries of the toolkit (cuBLAS, cuFFT) are not there, and the linker says so.

**Launches with attributes:** `cudaLaunchKernelEx`, `cudaLaunchCooperativeKernel` with `this_grid()`, `__cluster_dims__` and the attributes of kernel nodes, [as on a GB10](../tests/launch_attributes/README.md). A cooperative launch has at most 256 blocks here.

**Kernels in graphs:** launches into a stream that records become nodes, and `cudaGraphAddKernelNode` takes each kernel of the program, [as on a GB10](../tests/graph_kernels/README.md). Conditional nodes (IF, WHILE, SWITCH) run too, with `cudaGraphSetConditional` in kernels: [tests](../tests/graph_conditional/README.md). Kernels can launch graphs and change kernel nodes (`cudaGraphLaunch`, `cudaGetCurrentGraphExec`, `cudaGraphKernelNodeSetParam` and its like): [tests and what a GB10 does](../tests/graph_device/README.md).

**Measured:** 72 of the 138 sample directories of NVIDIA build without a change. Of the others 21 want OpenGL or EGL, 16 a library of the toolkit, and the rest functions that are not there yet. Of the 72, all that end within four minutes and use no random or timed numbers print what a GB10 prints, but for three: `dxtc` relies on the order of loads and stores in a race, `simpleAssert` ends at its `assert`, and `stereoDisparity` uses a video instruction.

With a toolkit whose nvcc makes the device code, [NVCC_OBJECTS.md](NVCC_OBJECTS.md), 93 build, five of them with `-rdc=true` as in their own makefiles. 67 print what a GB10 prints, among them those that only say which device they miss. 16 did not end in four minutes on a machine with much other work. The others:

- `simplePrintf`, `cdpSimplePrint` and `simpleCallback` print the same in another order, `fp16ScalarProduct` has random numbers.
- `dxtc` relies on the order in a race, and `simpleAssert` ends at its `assert`.
- `stereoDisparity` uses `vabsdiff4`, the kernel of `UnifiedMemoryPerf` waits for a word that the host writes behind the launch, and here a launch is over before the host goes on, so it stops with a reason, and `graphMemoryNodes` frees the memory of a graph in a stream, which is not there yet.
