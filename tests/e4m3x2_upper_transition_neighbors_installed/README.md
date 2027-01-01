# Packed E4M3 neighbors of the last finite midpoint

The last finite E4M3 rounding midpoint is 432, between 416 and 448.
The FP32 inputs pair the positive predecessor with the negative successor
in magnitude, and the positive successor with the negative predecessor:

- `0x43d7ffff` and `0xc3d80001`
- `0x43d80001` and `0xc3d7ffff`

Each pair runs in both lane orders with both public saturation selectors.
The public API uses nearest-even. CUDA 13.5.1 host and GB10 agree on
the golden words. An isolated toward-zero substitution rounds only the
higher-magnitude input down from 448 to 416 in magnitude. The other lane
retains its original encoding.

Compile `neighbors.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
