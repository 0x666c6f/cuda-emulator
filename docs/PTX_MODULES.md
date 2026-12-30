# PTX modules

`cuModuleLoadData()`, `cuLibraryLoadData()` and the functions of the linker take PTX, and `cuLaunchKernel()` runs its kernels: every program that brings its device code as text works, whether nvcc made it, NVRTC at run time, or another compiler. The numbers are those of a GB10 at nvcc's default options, as the PTX says where nvcc made one rounding of a product and a sum.

[tools/ptx_module.py](../tools/ptx_module.py) makes C++ of a module. There are two ways to use it.

**While the program runs.** The first launch of a kernel translates the module and compiles it, which takes seconds. [tools/emu_nvcc.py](EMU_NVCC.md) links a program for that by itself:

```
python3 tools/emu_nvcc.py main.cpp -lcuda -o program && ./program
```

With another compiler, link the whole library and export its names, and say how the tool starts:

```
g++ main.cpp -rdynamic -Wl,--whole-archive libcuda_emulator_sim.a -Wl,--no-whole-archive -ldl -pthread -o program
CUDA_EMULATOR_PTX="python3 tools/ptx_module.py" ./program
```

**Ahead.** The program needs no compiler then. It still loads the same text, by which the emulator finds the C++:

```
python3 tools/ptx_module.py module.ptx --strict -o module.cpp   # --strict: every instruction has to be there
```

`emu_nvcc.py` takes `module.cpp` or its object beside the other files. Without a tool and without this C++ a launch gives `CUDA_ERROR_NOT_SUPPORTED`.

**Modules of a toolkit:** if `CUDA_EMULATOR_NVCC` names the nvcc of a CUDA toolkit, `emu_nvcc.py -ptx`, `-cubin` and `-fatbin` have it make PTX for an `sm_121a`, so a Makefile that builds a fatbin for the driver's functions stays as it is. `<nvrtc.h>` is that of the toolkit then. A program that asks NVRTC for a cubin gets the PTX.

**What works:** integers, FP16, BF16, FP32 and FP64, carries, branches, `brx.idx`, functions, recursion, pointers to functions and virtual methods, all spaces of memory, variables of the module, also managed ones and those whose initial values are addresses, `extern .shared` memory, `printf`, `malloc`, `free`, cooperative launches, clusters, [launches from inside a kernel](../tests/device_launch/README.md) and every [instruction that inline PTX has](INLINE_PTX.md): atomics, tensor cores, bulk copies, barriers, textures.

**What stops or is refused:**

| Case | What happens |
|---|---|
| an instruction that is not there | the kernel stops if a thread comes to it, with its name. `--report FILE` lists them, `--strict` refuses the module |
| a cubin or a fatbin of nvcc | `CUDA_ERROR_INVALID_IMAGE`: it is code of the GPU |
| a launch into a stream that records | `CUDA_ERROR_NOT_SUPPORTED` |
| a cooperative launch with clusters, or with more than 256 blocks | stops |
| `assert` in a kernel | stops with the file, the line and the text. On a device the program goes on with error 710 |
| two modules of the same text, made ahead, with variables | stops: they would share them. Made at run time, each has its own |

`%globaltimer` is the host's clock with the time that lanes slept in `nanosleep`. `malloc` is the host's, so it does not end at the 8 MB of a device.

[tests/ptx_modules](../tests/ptx_modules/README.md): 340 kernels that cover the instructions one by one, and a module of 13 kernels from nvcc, with the bytes of a GB10.
