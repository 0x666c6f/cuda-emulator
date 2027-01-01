# Signed 32-bit XOR scans over tiles and coalesced groups

`cooperative_groups::inclusive_scan` and `exclusive_scan` with
`bit_xor<int>` run on tiles of width 1, 2, 4, 8, 16 and 32 and on 64 coalesced
groups. The masks are every prefix `~0u >> j` (cardinalities 32 down to 1)
and 32 irregular masks. The inputs include `INT_MAX`, `INT_MIN`, values close to both limits, `-1`, alternating limits
and hashed words. Rank 0 of an exclusive scan returns 0. Each lane writes its
input, rank, group size and both prefixes as little-endian 32-bit words;
lanes outside a coalesced group keep their guard words.

The control flips bit 0 of the rank-0 operand. The independent oracle
predicts which words change (3,300 of them) and every other word must stay.

`check.py` compares both captures with an independent Python oracle, then
runs the emulator under ascending, descending and seeded block and warp
schedules and requires byte equality with both GB10 captures.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2298):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o signed_scan_xor
./signed_scan_xor > gb10.bin
./signed_scan_xor fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 56,320 | 3b2d2c8c63be28d8377d306f1919da2fb276842b40a7110a2f339c8f999e6e55 |
| gb10-control.bin | 56,320 | 04199a4be5d8e2eac8f8457f8e13e1ae38ae781b079079887601c861d3bd1dee |
