# GB10 replay for 16-byte high-X layered reads

Spark A gate 1528 ran the CUDA 13.5 probe compiled with
`nvcc -std=c++17 -arch=sm_121a`. The inputs use row 0 and layer 1 of
a 3 × 2 × 3 layered surface. At X=48 and X=64 bytes, Clamp returns words
c1010200 through c1010203 from column 2, just like the legal Trap read
at X=32 bytes. Zero returns four zero words at both out-of-range offsets.

The CTest installs and relocates the emulator before building the
consumer. It compares all four returned words and all 288 backing bytes
per case, rejects Clamp and Zero swaps in both directions at each offset,
and tests both 96-byte CPU guards with independent deliberate corruptions.

The SHA-256 of `gb10_results.txt` is
`0d96231d1e06bcbc0132f85175f2b732850ccbb261c018ff1d72944da72e0049`.
