# The format of a CUDA array: `cudaGetChannelDesc`

[channel.cu](channel.cu) asks `cudaGetChannelDesc` about arrays of `cudaMallocArray` in every plain format: signed, unsigned and float, of 8, 16 and 32 bits, with 1, 2 and 4 channels. It also asks about arrays of `cudaMalloc3DArray` of each kind (1D, 2D, 3D, layered 1D and 2D, cubemap, layered cubemap, surface load and store, texture gather) in `float4` and `half2`, and about the three levels of two mipmapped arrays. Then the errors: a null desc, a null array, and both. 55 lines: the number, what is asked, the error, the five fields of the desc (filled with 0x5a before the call), and `cudaGetLastError` after it.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, `nvcc -O2 -std=c++17 -arch=sm_121a channel.cu`), the same in two runs. What it shows:

- The desc is the one the array was made with, for every kind of array and for each level of a mipmapped array. A float of 8 bits makes no array (`cudaErrorInvalidChannelDescriptor`, 20).
- A null desc is `cudaErrorInvalidValue` (1), also with a null array. A null array with a desc is `cudaErrorInvalidResourceHandle` (400) and leaves the desc as it was. `cudaGetLastError` gives the same error.
- Not here: a GB10 answers an array freed already with `cudaErrorContextIsDestroyed` (709) (gpuq 2837). The emulator of main does not keep track of freed arrays; that comes with the live arrays of #1484.

[check.py](check.py) runs the same calls on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10. Faults that must be noticed:

| Fault | Lines that change, of 55 |
|---|---|
| A null array is `cudaErrorInvalidValue`, as a null desc is (`replay null`) | 1 |

[installed.py](installed.py) does the same with an emulator that is installed and moved.
