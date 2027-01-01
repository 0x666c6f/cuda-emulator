# Signed 32-bit OR scans over tiles and coalesced groups

`cooperative_groups::inclusive_scan` and `exclusive_scan` with
`bit_or<int>` run on tiles of width 1, 2, 4, 8, 16 and 32 and on 64 coalesced
groups. The masks are every prefix `~0u >> j` (cardinalities 32 down to 1)
and 32 irregular masks. The inputs include `INT_MAX`, `INT_MIN`, values close to both limits, `-1`, alternating limits
and hashed words. Rank 0 of an exclusive scan returns 0. Each lane writes its
input, rank, group size and both prefixes as little-endian 32-bit words;
lanes outside a coalesced group keep their guard words.

The control flips bit 0 of the rank-0 operand. The independent oracle
predicts which words change (619 of them) and every other word must stay.

`check.py` compares both captures with an independent Python oracle, then
runs the emulator under ascending, descending and seeded block and warp
schedules and requires byte equality with both GB10 captures.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2298):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o signed_scan_or
./signed_scan_or > gb10.bin
./signed_scan_or fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 56,320 | cd43ac111955e9959986d342c03ba505f211e23ad3193f0b39b9769ca1886962 |
| gb10-control.bin | 56,320 | 4cf4698a6b4daa4f432ed5d9178178cdb85663b82f48b55177132237fe8e7964 |
