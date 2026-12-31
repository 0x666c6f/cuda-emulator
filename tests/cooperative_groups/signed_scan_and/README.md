# Signed 32-bit AND scans over tiles and coalesced groups

`cooperative_groups::inclusive_scan` and `exclusive_scan` with
`bit_and<int>` run on tiles of width 1, 2, 4, 8, 16 and 32 and on 64 coalesced
groups. The masks are every prefix `~0u >> j` (cardinalities 32 down to 1)
and 32 irregular masks. The inputs include `INT_MAX`, `INT_MIN`, values close to both limits, `-1`, alternating limits
and hashed words. Rank 0 of an exclusive scan returns 0. Each lane writes its
input, rank, group size and both prefixes as little-endian 32-bit words;
lanes outside a coalesced group keep their guard words.

The control flips bit 0 of the rank-0 operand. The independent oracle
predicts which words change (965 of them) and every other word must stay.

`check.py` compares both captures with an independent Python oracle, then
runs the emulator under ascending, descending and seeded block and warp
schedules and requires byte equality with both GB10 captures.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2298):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o signed_scan_and
./signed_scan_and > gb10.bin
./signed_scan_and fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 56,320 | 6cd0991aefc3849a4ccd3db25921adc9b6501c1060ea6385a67c42bde47834b7 |
| gb10-control.bin | 56,320 | 614fd210aea2df0be80c6fa29ff64083a5fea2232307f07b7e15788cf3ec3ef9 |
