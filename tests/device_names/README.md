# What the runtime says about a kernel

`emu/device_names.h` declares these calls under CUDA's own names, with the answers of a GB10:

- `cudaDeviceGetAttribute`, `cudaGetDeviceProperties` (values from `emu/gb10_device.h`, see `tests/device_queries`)
- `cudaFuncGetAttributes`, `cudaFuncSetAttribute`
- `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, `cudaOccupancyMaxPotentialBlockSize`, `cudaOccupancyMaxPotentialBlockSizeVariableSMem`, `cudaOccupancyAvailableDynamicSMemPerBlock`
- `cudaGetLastError`, `cudaPeekAtLastError`

`program.cu` is one source for nvcc and for the emulator. `gb10.txt` has its 1,154 lines from a GB10: the six large tables as digests, the others as they are. Three runs gave the same bytes.

    nvcc -std=c++17 --offload-arch=sm_121a tests/device_names/program.cu -o program && ./program > lines
    python3 tests/device_names/check.py digests lines

What the GB10 showed:

- One processor has 48 warps, at most 24 blocks and 102,400 bytes of shared memory for them. Each block takes 1,024 bytes more than it asks for.
- A kernel may ask for 49,152 bytes until `cudaFuncSetAttribute` says otherwise. A lower limit does not change the occupancy. Up to 101,376 bytes are possible.
- `cudaOccupancyMaxPotentialBlockSize` tries the limit itself and then multiples of 32. Of sizes that are equally good it gives the largest. A negative limit gives 0 and no error.
- A wrong argument of `cudaOccupancyMaxPotentialBlockSize` is an error that `cudaGetLastError` does not hear of. A successful `cudaFuncSetAttribute` makes it forget an earlier error.

Not covered: how many registers a kernel has is known only to nvcc. `numRegs` is 0 here, and the occupancy is that of a kernel with few registers. The sizes of static shared, constant and local memory in `cudaFuncAttributes` are 0 too, and the occupancy does not count static shared memory: add its size to `dynamicSMemSize`.
