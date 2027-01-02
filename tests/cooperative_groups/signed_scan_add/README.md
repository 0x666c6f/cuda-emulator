# Signed 32-bit plus scans over tiles and coalesced groups

`cooperative_groups::inclusive_scan` and `exclusive_scan` with
`plus<int>` run on tiles of width 1, 2, 4, 8, 16 and 32 and on 64 coalesced
groups. The masks are every prefix `~0u >> j` (cardinalities 32 down to 1)
and 32 irregular masks. The inputs include `INT_MAX`, `INT_MIN`, `-1`,
values close to both limits and hashed words, so most prefixes overflow and
wrap. Rank 0 of an exclusive scan returns 0. Each lane writes its input,
rank, group size and both prefixes; lanes outside a coalesced group keep
their guard words.

The control flips bit 0 of the rank-0 operand. It must change exactly
3,300 prefix words, every inclusive prefix and every exclusive prefix above
rank 0, and nothing else.

`check.py` compares both captures with an independent Python oracle, then
runs the emulator under ascending, descending and seeded block and warp
schedules and requires byte equality with both GB10 captures.

Capture on Spark A (CUDA 13.5.79, GB10, gpuq job 2295):

```sh
nvcc -O3 -std=c++17 -arch=sm_121a -x cu fixture.cu -o signed_scan_add
./signed_scan_add > gb10.bin
./signed_scan_add fault > gb10-control.bin
```

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| gb10.bin | 56,320 | 0d618d842c312b54886709151b3ac8baca63fb4d9341f5d8c086c689f33a1dbf |
| gb10-control.bin | 56,320 | bac4140f457a995b2408ffd458649ac22b2fd085ddff470f0e75034b182a083b |
