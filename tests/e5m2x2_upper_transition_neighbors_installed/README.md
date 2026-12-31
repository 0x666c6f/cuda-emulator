# Packed E5M2 neighbors of the last finite midpoint

The last finite E5M2 rounding midpoint is 53248, between 49152 and 57344.
The FP32 inputs pair the positive predecessor with the negative successor
in magnitude, and the positive successor with the negative predecessor:

- `0x474fffff` and `0xc7500001`
- `0x47500001` and `0xc74fffff`

Each pair runs in both lane orders with both public saturation selectors.
The public API uses nearest-even. CUDA 13.5.1 host and GB10 agree on
the golden words. An isolated toward-zero substitution rounds only the
higher-magnitude input down from 57344 to 49152 in magnitude. The other lane
retains its original encoding.

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
