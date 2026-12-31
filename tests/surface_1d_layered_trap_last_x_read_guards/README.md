# Guarded last-X 1D layered Trap reads

Spark A gate 1750 captured isolated pointer-out uint4 reads at byte
X=32 in layers 1 and 2. Each case seeds a fresh three-column,
three-layer array. The two 160-byte records in read-backing.hex hold
four little-endian 32-bit read words and the 144 bytes copied back
immediately after the read, in layer order.

The installed CTest relocates the package before linking its consumer.
It checks both complete hardware records and rejects independent
prefix and suffix guard corruptions in the CPU consumer.

Build capture.cu with CUDA 13.5 for sm_121a. Its stdin is the two
decoded layer seeds concatenated in layer order. Run it on Spark A
through gpuq to reproduce the binary records.
