# GB10 capture of 2D layered 16-byte Clamp writes

Spark A gate job 1334 completed with exit 0. The source preserves the frozen CUDA kernels and adds a host driver that reseeds for each case, checks CUDA return codes and copies the entire array to the host. The build used CUDA 13.5 with `nvcc -std=c++17 -arch=sm_121a capture.cu -o capture`. Hardware execution used the nonexclusive `gpuq` gate class.

`gb10_results.txt` contains 72 words in layer, row, column and component order for each of the three cases. At Y=0, layer=0, Clamp sends both byte offsets (-16 and -32) to column zero, with a different 16-byte value at each offset. The Zero control discards the -16 write and retains the seed array. Hashes in `parity_results.txt` cover the complete little-endian 288-byte arrays.

Use Run the `surface_2d_layered_clamp_x_low_write_uint4_installed` CTest. It installs the emulator, moves the prefix, builds the consumer, and compares the complete backing array with the capture. Both 64-byte CPU guards are unpadded and both deliberate corruptions must exit 4. The unchecked write ranges for X=-16 and X=-32 fit entirely within the prefix guard. The GPU capture covers the CUDA array.
