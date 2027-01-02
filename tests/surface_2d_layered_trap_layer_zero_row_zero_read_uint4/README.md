# GB10 replay for a legal 16-byte Trap read in layer 0

Spark A gate 1645 ran the CUDA 13.5 probe compiled with
`nvcc -std=c++17 -arch=sm_121a`. On a 3 × 2 × 3 layered surface,
a pointer-out Trap read at X=16 bytes, row 0, layer 0 returns words
c1000100 through c1000103. The controls read row 0 of layer 1 and
row 1 of layer 0. All three reads use legal coordinates.

CTest installs and relocates the emulator before building the consumer.
It checks all four returned words and all 288 backing bytes per case,
rejects both wrong-position substitutions, and tests both 96-byte CPU
guards with independent deliberate corruptions.

The SHA-256 of `gb10_results.txt` is
`49a3deb56d26da05593b1adff3671ca169357340d0d9e387ad4f69621e86f3d5`.
