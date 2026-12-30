# tools/emu_nvcc.py as the compiler of a project

`project/` is a small project of two host languages: three `.cu` files, a host source, two headers, an archive and a Makefile. It has launches of functions and templates, `extern __shared__` and `__shared__` arrays, constants, inline PTX, the functions of `<math.h>` for `float` and `double`, the limit of shared memory of a kernel, and questions to the runtime from device and host files. `project.gb10.txt` is what the same files print on a GB10:

    make NVCC=nvcc ARCH=-arch=sm_121a OUT=out && out/program

`cccl/sorted.cu` has Thrust, CUB, a launch of its own and FP64 functions in one source, behind a header that defines macros for CCCL (`cccl.gb10.txt`, `nvcc -arch=sm_121a -std=c++17 -O2 -fmad=false`). Each was run three times with the same output.

| Part | Holds |
|---|---|
| `project` | the lines of the GB10 in both orders of the blocks. A second `make` does nothing, and the dependency files name the headers |
| `options` | 14 command lines: names long and short, glued, with `=`, lists with commas, `@files`, `-x cu`, `-odir`, `-M`, `-E`. An error has its line in the source. With a folder that stands for a toolkit: its nvcc gets the options of a module, and its `nvrtc.h` gives PTX in place of a cubin |
| `refused` | 12 command lines that change numbers or ask for device code stop with a message and leave no file |
| `faults` | FP64 functions of the host, and launches that do not hear of the limit: both show |
| `cccl` | the source with Thrust and CUB, where a toolkit's headers are there |

What the GB10 showed about the limit: `cudaFuncSetAttribute` counts for launches in both directions. A kernel with a limit of 1,000 bytes refuses a launch with 1,004, and one with a limit of 0 any launch with dynamic shared memory. The limit belongs to one instance of a template. If a launch leaves the types to its arguments, the emulator finds the kernel when the parameters are exactly the arguments' types. Otherwise it stops if the limits of the kernels leave the answer open.
