# 16-byte negative-layer Zero read

The CUDA 13.5 probe was built for sm_121a and run on GB10 in gate 1434.
Each read uses X=16 bytes and Y=1 on a 3 × 2 × 3 layered surface.
The valid layer 0 read returns the seeded four words. The layer -1
Zero read returns four zero words. The Clamp control at layer -1
returns the distinct seeded words from layer 2. All three reads
preserve the complete 288-byte backing array.

CTest installs and relocates the package before building its consumer.
The consumer checks the full backing array and both unpadded 96-byte
guards. The checker verifies the exact read words and detects
independent prefix and suffix guard faults. The prefix fault targets
the byte an unchecked layer -1 access would reach.
