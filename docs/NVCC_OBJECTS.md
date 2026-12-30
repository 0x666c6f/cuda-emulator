# Programs that nvcc compiles

With the nvcc of a CUDA toolkit, a program can run in the emulator with the device code that nvcc makes. nvcc compiles every source, and [tools/emu_nvcc.py](EMU_NVCC.md) links the objects with the emulator in place of CUDA's runtime:

```
export CUDA_EMULATOR_NVCC=/usr/local/cuda/bin/nvcc CUDA_EMULATOR_DEVICE_CODE=nvcc
make NVCC="python3 $EMULATOR/tools/emu_nvcc.py"
```

| | Without | `CUDA_EMULATOR_DEVICE_CODE=nvcc` |
|---|---|---|
| Needs a CUDA toolkit | — | ✓ |
| Needs a GPU | — | — |
| Kernels are | the C++ of the source | [the PTX of nvcc](PTX_MODULES.md) |
| `a * b + c` has [one rounding or two as `nvcc` and `ptxas` decide](PTX_MODULES.md#a--b--c) | — | ✓ |
| `-use_fast_math`, `-ftz=true` and their like | — | ✓ |
| Headers | those of the emulator | those of the toolkit |
| A name of a line in a message | ✓ | — |

nvcc gets `-gencode arch=compute_121a,code=compute_121a -no-compress` in place of the options for a device, so the objects have PTX for a GB10. The link takes the PTX out of them, makes C++ of it and compiles that into the program.

**Several sources that share device code** (`-rdc=true`, `-dc`, `-dlink`) work: the link joins their PTX to one module, as `nvlink` joins their code. It refuses a name that no source or two sources define. Launches from inside a kernel work this way too, and `-lcudadevrt` is not needed.

**With an object that is there already:** give nvcc these two options, and link with `emu_nvcc.py kernels.o main.o -o program`.

**Not there:**
- Compressed PTX, and objects with nothing but code of the GPU: the program stops when it starts, and says which options to give.
- `cudaLaunchKernelExC` with other attributes than the cluster dimension, cooperative, the priority and the serialization of a stream: stops.
- `numRegs` of `cudaFuncGetAttributes` is 0, as only `ptxas` knows it. The occupancy is that of a kernel with few registers.
- Other libraries of the toolkit (cuBLAS, cuFFT) have code of the GPU alone.

[tests/nvcc_objects](../tests/nvcc_objects/README.md) holds a program to the 55 lines of a GB10.
