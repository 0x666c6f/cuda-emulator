# The functions of the runtime that a kernel can call

CUDA has some 30 of the runtime's functions for kernels too: questions about the device and about kernels, the last error, memory, copies, sets, streams and events. Launches are in [device_launch](../device_launch/README.md), graphs in [graph_device](../graph_device/README.md).

[kernels.h](kernels.h) has 52 launches that ask them. `program.cu` launches the kernels by the runtime, and `driver.cpp` from a module. Both printed the same 144 lines on a GB10, in one process and with each launch in its own: `gb10.txt`.

    nvcc -std=c++17 -arch=sm_121a -rdc=true tests/device_runtime/program.cu -o program -lcudadevrt && ./program
    python3 tools/emu_nvcc.py -std=c++17 -rdc=true tests/device_runtime/program.cu -o program -lcudadevrt && ./program
    nvcc -std=c++17 -arch=sm_121a -rdc=true -ptx tests/device_runtime/module.cu -o module.ptx                   # nvcc 13.5
    nvcc -std=c++17 -arch=sm_121a -rdc=true -c module.cu && nvcc -arch=sm_121a -dlink -cubin module.o -lcudadevrt -o module.cubin && g++ -std=c++17 driver.cpp -lcuda && ./a.out module.cubin

A line has `error/last error behind it(value)` for each call. `changed 8+20:0` means 20 bytes from 8 on that are 0 now, and `128+64:1..` 64 bytes that count up from 1.

| Part | What it does |
|---|---|
| `replay` | the program in two orders of blocks. Four launches ask about a kernel that has shared memory of its own, which C++ does not know. Their answers are for one that has none |
| `driver` | all 144 lines, with the PTX of nvcc |
| `stops` | ten calls that the emulator refuses, each with its reason |
| `faults` | six wrong rules, and the launches that differ then |

What the GB10 showed, and CUDA's text does not say:

- **The last error** belongs to a thread and a launch. The last of several stays. `cudaDeviceGetLimit`, `cudaGetDeviceCount`, the occupancy and the functions for nodes of graphs give errors that it does not hear of.
- **`cudaRuntimeGetVersion`** gives 6000 in a kernel and 13050 on the host. `cudaDeviceGetAttribute` gives 1 for the NUMA node, and 0 without an error for the attributes of device 1, which is not there. Others are as on the host. `cudaDeviceGetLimit` knows the limits 7, 8 and 10 too.
- **The occupancy** for no threads gives the error 1 and writes 0. For more than 1,024 threads it writes 0 without an error. All flags are taken.
- **`cudaFuncGetAttributes`** writes no `cacheModeCA`, `maxDynamicSharedSizeBytes` and `preferredShmemCarveout`.
- **Copies** go from device to device: `cudaMemcpyDeviceToDevice` or `cudaMemcpyDefault`, else 21. With no bytes nothing is looked at. The pitch must have room for a row only if there are two rows, and `ysize` for the height only if there are two slices: 12 for a copy, 1 for a set. Positions are not looked at.
- **Sets** wrote 0 for every value. The emulator stops at another value.
- **Streams** take the flags 0 and 1, and **events** only 2 and 3, that is with `cudaEventDisableTiming`.
- **`cudaEventRecordWithFlags`** is declared for kernels, but `libcudadevrt` of CUDA 13.5 does not have it, so nvcc cannot link such a program. The emulator stops there.

Not compared: `numRegs`, which is 0 here, and `cudaDevAttrAtomicReductionSupported`, which the driver of the GB10 (580) does not know.
