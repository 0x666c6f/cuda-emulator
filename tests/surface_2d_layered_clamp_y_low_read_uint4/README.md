# GB10 replay for 16-byte negative-Y layered reads

Spark A gate 1500 ran the CUDA 13.5 probe compiled with
`nvcc -std=c++17 -arch=sm_121a`. The inputs use X=16 bytes and layer 1 of
a 3 × 2 × 3 layered surface. At Y=-1 and Y=-2, Clamp returns words
c1010100 through c1010103 from row 0, just like the legal Trap read.
Zero returns four zero words at both out-of-range rows.

The CTest installs and relocates the emulator before building the
consumer. It compares all four returned words and all 288 backing bytes
per case, rejects both Zero-for-Clamp substitutions, and tests both
96-byte CPU guards with independent deliberate corruptions.

The SHA-256 of `gb10_results.txt` is
`b01ec1b720f0e0548d472b1e222cde7714aa69f1ebe4e940790f4a365e5dd139`.
