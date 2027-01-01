# The texture objects of the driver: `cuTexObject*`

[objects.cu](objects.cu) makes texture objects with `cuTexObjectCreate` over a CUDA array, a mipmapped array (with and without a view), linear memory and pitched memory of the runtime, with each set of flags, every format and 1 to 4 channels, and reads back what `cuTexObjectGetTextureDesc`, `cuTexObjectGetResourceDesc` and `cuTexObjectGetResourceViewDesc` give, and what the runtime (`cudaGetTextureObjectTextureDesc`, `cudaGetTextureObjectResourceDesc`) gives for the same handle. It reads through a driver object and through a runtime one over the same array, destroys each with the other path's call, and asks the calls with null, zero and wrong arguments. 142 lines.

[gb10.txt](gb10.txt) is the output of a GB10 (`sm_121a`, CUDA 13.5, driver 580.196.07, `nvcc -O2 -std=c++17 -arch=sm_121a objects.cu -lcuda`), the same in two runs. What it shows:

- A driver texture object is a runtime one: the runtime reads it back, reads through it give the words of a runtime object over the same array, and each path destroys the objects of the other.
- `cuTexObjectGetTextureDesc` gives back the description as it was given, flags and all (also 0x04 and 0x08), but leaves the border color as it was. The runtime reads `CU_TRSF_NORMALIZED_COORDINATES`, `CU_TRSF_SRGB` and `CU_TRSF_DISABLE_TRILINEAR_OPTIMIZATION`. It reads `CU_TRSF_READ_AS_INTEGER`, texels of floats and texels of 32 bits as `cudaReadModeElementType`.
- Flags above 0x3f are refused with `CUDA_ERROR_INVALID_VALUE` (1). So is `CU_TRSF_SEAMLESS_CUBEMAP` over an array that is not a cubemap.
- Without a view, `cuTexObjectGetResourceViewDesc` returns 0 and writes nothing.
- Linear memory takes 1, 2 and 4 channels of the 8 formats, a size of 0 too. 3 channels, format 0 and 0x7f are refused. A pitch of 24 bytes is refused.
- A null object, resource, texture, array or linear pointer, resource flags, resource type 4, an address mode of 4 and filter modes of 2 are 1. `cuTexObjectDestroy` returns 0 for 0, for an object destroyed already and for one never made. The getters return 1 for a null output and for a destroyed object.

[check.py](check.py) runs the same calls on the emulator ([replay.cpp](replay.cpp)) and asks for every line of the GB10. Faults that must be noticed:

| Fault | Lines that change, of 142 |
|---|---|
| `cuTexObjectGetTextureDesc` writes the border color back, as the runtime does (`replay border`) | 10 |
| `cuTexObjectDestroy` refuses 0 and objects it does not know (`replay destroy`) | 3 |

[installed.py](installed.py) does the same with an emulator that is installed and moved. Driver arrays (`cuArrayCreate` and the rest, EMU-TEXTURE-DRIVER-ARRAYS-01) and the stream-capture refusal of these calls come after this.
