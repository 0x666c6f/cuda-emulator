# GB10 replay for a legal 16-byte Trap read in the last layer

Spark A gate 1632 ran the CUDA 13.5 probe compiled with
`nvcc -std=c++17 -arch=sm_121a`. On a 3 × 2 × 3 layered surface,
a pointer-out Trap read at X=16 bytes, row 0, layer 2 returns words
c1020100 through c1020103. The controls read row 0 of layer 1 and
row 1 of layer 2. All three reads use legal coordinates.

CTest installs and relocates the emulator before building the consumer.
It checks all four returned words and all 288 backing bytes per case,
rejects both wrong-position substitutions, and tests both 96-byte CPU
guards with independent deliberate corruptions.

The SHA-256 of `gb10_results.txt` is
`52425a566b8a16f985a7469c783a13a2cec873856adb1dafcee61d99b3ba89b9`.
