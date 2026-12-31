# Packed E3M2 neighbors of the last finite halfway point

The last finite E3M2 rounding midpoint is 26.0, between 24.0 and 28.0.
The probe pairs the positive predecessor (`0x41cfffff`) with the negative
value immediately above 26.0 in magnitude (`0xc1d00001`). It also pairs
the positive successor (`0x41d00001`) with the negative value immediately
below 26.0 in magnitude (`0xc1cfffff`). Each pair runs in both lane orders
under all four public rounding modes.

CUDA 13.5.1 host and GB10 agree on the golden words. Each mode emits four
words in source order. Substituting toward-zero for nearest-even changes
each of the four nearest-even words to its toward-zero counterpart.
The other twelve words retain their original bytes.

Compile `underflow.cu` as C++17 against CUDA 13.5.1 for the host reference.
Build it with `nvcc -std=c++17 -arch=sm_121a` and run on GB10 to regenerate
the hardware reference.
