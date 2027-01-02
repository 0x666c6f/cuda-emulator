# GB10 replay for a 16-byte negative-X layered read

Spark A gate 1580 ran the CUDA 13.5 probe compiled with
`nvcc -std=c++17 -arch=sm_121a`. At X=-16 bytes, row 0, layer 1 of a
3 × 2 × 3 layered surface, Clamp returns words c1010000 through c1010003,
matching the legal Trap read from column 0. Zero returns four zero words.
The legal read at column 2, row 1, layer 0 gives the distinct adjacent
words c1001200 through c1001203 that an unchecked linear read would see.

CTest installs and relocates the emulator before building the consumer.
It compares all four returned words and all 288 backing bytes per case,
rejects the adjacent and Zero results substituted for Clamp, and checks
both 96-byte CPU guards with independent deliberate corruptions.

The SHA-256 of `gb10_results.txt` is
`efbe2814467f41e92a7c4b10f525e6d65db407690b7a0c76025d8a997c13ee91`.
