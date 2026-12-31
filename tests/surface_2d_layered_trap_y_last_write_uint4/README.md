# GB10 replay for a legal 16-byte Trap write in the last row

Spark A gate 1697 ran the CUDA 13.5 probe compiled with
`nvcc -std=c++17 -arch=sm_121a`. On a 3 × 2 × 3 layered surface, an
aligned write at X=16 bytes in layer 1 stores words 11a2b3c4, 22d5e6f7,
3308192a, and 443b4c5d. The intended write is in row 1. A separate
freshly seeded array receives the same write in row 0.

CTest installs and relocates the emulator before building the consumer.
It checks all 16 written bytes and the 272 untouched bytes per case,
rejects the wrong-row result substituted for the intended result, and
tests both 96-byte CPU guards with independent deliberate corruptions.

The SHA-256 of `gb10_results.txt` is
`40cb45eee41291f666e3adbb6b24d5348a8e288d217677ee26261b9a1d8310e8`.
