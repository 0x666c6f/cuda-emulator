# The arrays of the driver: `cuArray*`, `cuMemcpy*A*` and `cuMipmappedArray*`

[arrays.cu](arrays.cu) makes arrays with `cuArrayCreate` of every format and 1 to 4 channels, 1D and 2D, with sizes at and past the limits and wrong formats and channels. It makes 3D, layered, cubemap, surface and gather arrays with `cuArray3DCreate` and each flag, and reads them back with `cuArrayGetDescriptor`, `cuArray3DGetDescriptor` and `cudaArrayGetInfo`. It reads a runtime array with the driver and frees arrays across the two. It copies bytes with `cuMemcpyHtoA`, `cuMemcpyAtoH`, `cuMemcpyAtoD`, `cuMemcpyDtoA`, `cuMemcpyAtoA` and the two stream forms at offsets and counts at and past the end, and into a 2D array. It makes mipmapped arrays of each shape, flag and number of levels and reads each level (also through `cudaGetMipmappedArrayLevel`). It asks `cuArrayGetPlane`, and every call with null arguments. 858 lines.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a arrays.cu -lcuda`), the same in two runs. What it shows:

- A driver array is a runtime one: each path reads and frees the arrays of the other, and a level of a driver mipmapped array is the runtime's level.
- Formats of 8, 16 and 32 bits, signed or not, halves and floats take 1, 2 or 4 channels. 3, 0, 5 and 8 channels, formats 0, 4, 0x7f and NV12 are `CUDA_ERROR_INVALID_VALUE` (1). So are a width of 0, a 1D array wider than 131072 and a 2D one higher than 65536.
- The flags of `cuArray3DCreate` follow the runtime's rules for layered, surface, cubemap and gather arrays, and are given back. `CUDA_ARRAY3D_VIDEO_ENCODE_DECODE` is kept too. Depth texture, color attachment, 0x200 and 0x400 are refused.
- The copies of bytes take the first row of an array. An offset and a count past it are 1, and a count of 0 is 0 even at the end. A null host or device pointer is 1.
- `cuArrayDestroy` of a level of a mipmapped array returns 0 and the level stays. A null array or mipmapped array is `CUDA_ERROR_INVALID_HANDLE` (400), and a freed array `CUDA_ERROR_CONTEXT_IS_DESTROYED` (709). An array of one plane has no plane (1).
- `numMipmapLevels` of 0 is one level, and more levels than the size has are the ones it has.

Not asked, because the emulator fails closed with a message there (`CUDA_ERROR_NOT_SUPPORTED`): sparse and deferred-mapping arrays and the normalized formats of the driver (`CU_AD_FORMAT_UNORM_INT8X1` and the others), which a GB10 makes (gpuq job 2695).

[check.py](check.py) runs the same calls on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10. Faults that must be noticed:

| Fault | Lines that change, of 858 |
|---|---|
| `cuArrayDestroy` refuses a level of a mipmapped array, as `cudaFreeArray` does (`replay level`) | 28 |
| `cuArray3DGetDescriptor` gives no flags (`replay flags`) | 119 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
