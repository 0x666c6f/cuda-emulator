# Multicast to ranks 8 to 11 of a 12-block cluster

The fixtures on main test multicast in 4- and 8-block clusters, so their masks never have bits 8 to 11. This one runs 2 clusters of 12 blocks, the non-portable size a GB10 runs once the kernel allows it.

In each of 4 cases, one rank sends 32 bytes to the same offset of every block in its mask:

| Case | Sender | Mask | Receivers |
|---|---|---|---|
| high-ranks | 0 | `0xF00` | ranks 8 to 11 only |
| sparse | 11 | `0xA5A` | ranks 1, 3, 4, 6, 9 and 11, the sender too |
| all | 5 | `0xFFF` | all 12 |
| one-high | 2 | `0x800` | rank 11 alone |

**What it checks:**
- Every block records its 28 data words, guards included.
- The sender records the `uint2` of `__cluster_map_shared_multicast`: x is `rank * 16 MiB + 0x400 + 48`, and y is the mask.
- Over 4 cases × 24 blocks, that is 2,880 words.

**Control (`--wrong-mask`):** it folds ranks 8 to 11 of each mask onto ranks 4 to 7, as an 8-bit mask field would. The mask stays non-empty, and 296 words must then differ from the intended result.

**One source for both sides:** `check.cpp` builds for both.
- nvcc builds it unchanged for sm_121a. There, `cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster` delivers the bytes, and an mbarrier counts them.
- The host compiler builds it for the emulator. There, the sender resolves each block of the mask with `emu::cluster_multicast_target`, as `tests/cluster_multicast_2x2x1_probe` does.

GB10: gate 2297 on Spark A gave the 192 block records of both modes in `gb10-2297.txt`. `installed.py` compares a relocated installed consumer's `--capture` output with them line for line.
