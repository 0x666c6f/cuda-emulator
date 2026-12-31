# GB10 replay for a 16-byte upper-layer read

Spark A gate 1555 ran the CUDA 13.5 probe compiled with
`nvcc -std=c++17 -arch=sm_121a`. The inputs use X=16 bytes and row 1 in
a 3 × 2 × 3 layered surface. At layer 3, Clamp returns words c1021100
through c1021103 from layer 2, matching the legal Trap read. The legal
Trap read from layer 1 returns distinct words c1011100 through c1011103.
Zero at layer 3 returns four zero words.

CTest installs and relocates the emulator before building the consumer.
It compares all four returned words and all 288 backing bytes per case,
rejects the layer-1 and Zero results substituted for Clamp, and checks
both 96-byte CPU guards with independent deliberate corruptions.

The SHA-256 of `gb10_results.txt` is
`ab947b81a498bb312b25a4ec2d00fcfa9584c931f3d64652a0b69271cddc826b`.
