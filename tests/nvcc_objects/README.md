# Objects of nvcc

[docs/NVCC_OBJECTS.md](../../docs/NVCC_OBJECTS.md) says how a program is built this way.

`kernels.cu` with `host.h` is a CUDA program: template and static kernels, a structure by value, variables of the device, constant and managed ones and one that only a kernel names, shared memory of kernels and of launches, limits and occupancy, launches that CUDA refuses, a cooperative launch, clusters, kernel nodes and a stream that records. `gb10.txt` has the 55 lines that it prints on a GB10, twice the same:

    nvcc -std=c++17 -arch=sm_121a tests/nvcc_objects/kernels.cu -o program && ./program

| Part | Holds |
|---|---|
| `container` | the same `host.h` without nvcc: `stubs.cpp` has what nvcc puts into an object for the host, `kernels.ptx` is the device code that nvcc 13.5 made, and `check.py` puts it into nvcc's container, beside code for another device. The lines of the GB10, in both orders of the blocks |
| `apart` | `apart/first.cu` and `apart/second.cu` with `-rdc=true`: each calls functions of the other and uses its variables, both have a static function of one name, a template for the same type and a string. A kernel of one launches a kernel of the other from inside, and one launch there is refused. `first.ptx` and `second.ptx` are nvcc's, the second object lies in an archive, and `apart/gb10.txt` has the 11 lines. Without the second object the link says which name no source defines |
| `refused` | an object with nothing but code of the GPU, one with compressed PTX, one for a later device, one that lacks a kernel, and no nvcc: each with its reason |
| `nvcc` | `kernels.cu` and `apart/` by nvcc itself, where CMake gets `-DCUDA_EMULATOR_TEST_NVCC=/path/to/nvcc` |

What the GB10 showed:

- A launch may have 49,152 bytes of shared memory less those that the kernel has itself: 45,056 for one with 4,096. `cudaFuncSetAttribute` replaces that number, and the kernel's own bytes come on top of it.
- The occupancy counts both: 102,400 bytes for a processor, and 1,024 more for each block.
- `cudaMemcpyToSymbol` with too many bytes gives 1, and the functions for symbols give 13 for a variable of the host.
- A function of the host in place of a kernel gives 400.
- A launch from inside a kernel with 1,025 threads gives that thread the error 9, and the host hears nothing.
- nvcc registers constants of the headers whose place for the host can only be read. A program that writes their values there stops at once.
