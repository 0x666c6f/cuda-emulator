# GB10 replay for a legal 16-byte Trap overwrite

Spark A gate 1681 ran the CUDA 13.5 probe compiled with
`nvcc -std=c++17 -arch=sm_121a`. On a 3 × 2 × 3 layered surface, an
aligned write at X=16 bytes, row 0, stores words 11a2b3c4, 22d5e6f7,
3308192a, and 443b4c5d. The intended write is in layer 2. A separate
freshly seeded array receives the same write in layer 1.

CTest installs and relocates the emulator before building the consumer.
It checks all 16 written bytes and the 272 untouched bytes per case,
rejects the wrong-layer result substituted for the intended result, and
tests both 96-byte CPU guards with independent deliberate corruptions.

The SHA-256 of `gb10_results.txt` is
`4f02b11f979e9bdd8539d8b7572c76eb2b57e5d50d9e119670b40b68726670e1`.
