# Two-hop distributed shared-memory halfword load

The payload at byte offset two of an aligned static array is read as a
`uint16_t`. The two adjacent halfwords guard the offsets on both sides.
Off-diagonal readers in `2x2x2` clusters flip X, then transpose Y/Z on
the selected remote pointer. The rank tables specify both exact sources
independently of the kernel's coordinate calculation.

Both grids check 16 intermediate and 16 final payloads, 64 remote
guard halfwords and 96 local halfwords. The wrong-axis control swaps
X/Y on the second hop, matches each exact alternate payload and its
guards, and rejects eight intended final payloads per grid. The
relocated installed consumer compares all 64 block records and 576
halfwords across both modes with Spark A gate 1692. The wrong-axis
run must match all 16 alternate reads and exit 1 with eight rejected
intended payloads per grid.

The reference contains only the unchanged BLOCK lines from the retained
GB10 log (raw SHA-256 `002937a4280eac4077268b66fb75ab65cfa759792e1d1f03373c400a30b3397c`).
