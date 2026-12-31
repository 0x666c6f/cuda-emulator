# GB10 replay for 16-byte high-Y layered reads

Spark A gate 1448 ran the CUDA 13.5 probe compiled with `nvcc -std=c++17
-arch=sm_121a`. The inputs use X=16 bytes and layer 1 of a 3 × 2 × 3
layered surface. At Y=2 and Y=3, Clamp returns words c1011100 through
c1011103 from row 1, just like the legal Trap read. Zero returns four
zero words at both out-of-range rows.

The CTest installs and relocates the emulator before building the
consumer. It compares all four returned words and all 288 backing bytes
per case, rejects both Zero-for-Clamp substitutions, and tests both
96-byte CPU guards with independent deliberate corruptions.

The SHA-256 of `gb10_results.txt` is
`8fc8af22650b9ddfabccc27c4ce9ee91a7936c3661bd13f65fe0c28d2f04b805`.
