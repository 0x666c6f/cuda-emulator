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

**What works:** integers, FP16, BF16, FP32 and FP64, carries, branches, `brx.idx`, functions, recursion, pointers to functions and virtual methods, all spaces of memory, variables of the module, also managed ones and those whose initial values are addresses, `extern .shared` memory, `printf`, `malloc`, `free`, cooperative launches, clusters, [all attributes of launches and nodes](../tests/launch_attributes/README.md), [launches from inside a kernel](../tests/device_launch/README.md), [graphs that a kernel launches or changes](../tests/graph_device/README.md), [the functions of the runtime for kernels](../tests/device_runtime/README.md) and every [instruction that inline PTX has](INLINE_PTX.md): atomics, tensor cores, bulk copies, barriers, textures.

**What stops or is refused:**

| Case | What happens |
|---|---|
| an instruction that is not there | the kernel stops if a thread comes to it, with its name. `--report FILE` lists them, `--strict` refuses the module |
| an indirect `call` to a value that is no function of the module the call may reach (with `.calltargets`, one of its list; with `.callprototype`, any function of the module) | stops by name. A GB10 ends the kernel with error 700 ([tests](../tests/ptx_module_calls/README.md)). The register is compared with the functions, never called as an address |
| an indirect `call` to a function whose sizes of results or parameters differ from the `.callprototype` | stops by name: PTX leaves it undefined (a GB10 happened to give a result) |
| an indirect `call` without a `.callprototype` or `.calltargets` label | the module is refused, as by `ptxas` |
| a cubin or a fatbin of nvcc | `CUDA_ERROR_INVALID_IMAGE`: it is code of the GPU |
| a cooperative launch with clusters, or with more than 256 blocks, and a preferred cluster of more than 12 | stops |
| `cudaGraphLaunch` in a kernel that no graph runs | stops. A GB10 refuses the launch of such a kernel with 801 |
| `assert` in a kernel | stops with the file, the line and the text. On a device the program goes on with error 710 |
| two modules of the same text, made ahead, with variables | stops: they would share them. Made at run time, each has its own |

### a * b + c

`ptxas` makes one `fma` of a `mul` and an `add` or `sub` that have no rounding mode, so the bits of a result depend on it. The module gets the same operations. `ptxas` 13.5 was asked with some 150 short kernels, and its rule is:

- Neither has a rounding mode (`mul.rn` and `add.rn` stay), both have the same type and `.ftz`, and the `mul` has no `.sat`. FP16, BF16, FP32 and FP64 follow the rule.
- All uses of the product are such adds in its block, also through `mov` and `neg`. One other use, and it stays a `mul`. An add of the product to itself is another use.
- If both operands are products: first the products that have a single use are taken, then the others in the order of the adds. A product that is the addend of an `fma` stays a `mul` for the adds after it. The first operand goes first.
- A block ends at a branch, at a guarded load, store or barrier, at `call`, `membar` and `fence`, and at a division, `rcp` or `sqrt` with a rounding mode or a 64-bit integer division, as these become several blocks. A guard at an `add` does not end it.

The tests have 139 such kernels, 60 of them random. 140 more random ones ran beside them. All gave the bytes of a GB10.

**What differs:** `ptxas` unrolls loops, and how often is its choice. A product that goes around a loop to an `add` at its beginning is then fused in some rounds and not in others. Here it stays a `mul`. `--report FILE` has their number as `carried`.

`%globaltimer` is the host's clock with the time that lanes slept in `nanosleep`. `malloc` is the host's, so it does not end at the 8 MB of a device.

A module reads some special registers from the launch, before the ones that inline PTX has: `%envreg1` and `%envreg2` point to the workspace of a cooperative launch, where `cooperative_groups` counts the blocks that arrive, and are null in another launch; `%current_graph_exec` is the graph that runs the kernel; `%globaltimer`, `%globaltimer_lo` and `%globaltimer_hi` are the clock above; `%clock64` and `%is_explicit_cluster` are those of the launch too.

[tests/ptx_modules](../tests/ptx_modules/README.md): 483 kernels that cover the instructions one by one and the rule for `a * b + c`, and a module of 14 kernels from nvcc, with the bytes of a GB10.
