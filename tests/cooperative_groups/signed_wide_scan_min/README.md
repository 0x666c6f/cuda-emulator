# Signed 64-bit minimum scans over tiles and coalesced groups

`cooperative_groups::inclusive_scan` and `exclusive_scan` with
`less<long long>` run on tiles of width 1, 2, 4, 8, 16 and 32 and on 64 coalesced
groups. The masks are every prefix `~0u >> j` (cardinalities 32 down to 1)
and 32 irregular masks. The inputs include `LLONG_MAX`, `LLONG_MIN`, values at the 32-bit word boundary, `-1`, alternating limits
and hashed words. Rank 0 of an exclusive scan returns 0. Each lane writes its
input, rank, group size and both prefixes as little-endian 32-bit words;
lanes outside a coalesced group keep their guard words.

The control flips bit 0 of the rank-0 operand. The independent oracle
predicts which words change (819 of them) and every other word must stay.

`check.py` compares both captures with an independent Python oracle, then
runs the emulator under ascending, descending and seeded block and warp
schedules and requires byte equality with both GB10 captures.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2298):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o signed_wide_scan_min
./signed_wide_scan_min > gb10.bin
./signed_wide_scan_min fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 90,112 | 588eca8e6ea7c39fe1ef3e45798b9a69066601c9b5483c94379ebf7d338370b0 |
| gb10-control.bin | 90,112 | c318be5ef1c906f39b2f1f43517484f2adf327793e322f2ccfe051e3becaadc9 |
