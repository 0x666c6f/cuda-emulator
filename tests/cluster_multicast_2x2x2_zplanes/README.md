# Portable `2x2x2` Cross-`z`-Plane Multicast Rank-Encoding Fixture (`cluster_multicast_2x2x2_zplanes`)

Isolated CPU-first standalone fixture (`cluster_multicast_2x2x2_zplanes`, registered under `CUDA_EMULATOR_FIXTURES` with label `standalone_fixture`) verifying `2x2x2` 3D cluster multicast rank encoding and sparse cross-`z`-plane delivery (`0x5A` and `0xA5`).

Both the `2x2x1` (`tests/cluster_multicast_2x2x1_probe/`) and CPU-boundary (`tests/cluster_multicast_bounds/`) submissions are kept untouched.

## Frozen Cases (`frozen_ref.txt`, 1,120 `uint32_t` words = 4,480 bytes)

- **`encode_2x2x2_zplanes` (160 words):** Freezes per-block source markers `(rank, rx, ry, rz)` and `__cluster_map_shared_multicast` `(x, y)` for own dynamic `smem` (`0`, `255`) and cross-`z` peer `r ^ 4` (`0`, `255`) under sparse masks `0x5A` and `0xA5`.
- **`delivery_z_0x5A` (480 words):** Sender rank `1` (`(1,0,0)`, `z = 0`) delivers 32 B to slot `[8..15]` with `mask = 0x5A`, touching `{1, 3}` on `z = 0` and `{4, 6}` on `z = 1` while leaving `{0, 2}` (`z = 0`) and `{5, 7}` (`z = 1`) plus all leading/trailing guard words untouched.
- **`delivery_z_0xA5` (480 words):** Sender rank `5` (`(1,0,1)`, `z = 1`) delivers 32 B to slot `[16..23]` with `mask = 0xA5`, touching `{0, 2}` on `z = 0` and `{5, 7}` on `z = 1` while leaving `{1, 3}` (`z = 0`) and `{4, 6}` (`z = 1`) plus all surrounding guard words untouched.
- **Schedules & `z`-flattening controls:** Verified across 4 schedules (`ascending/legacy`, `descending/ascending`, `seeded:7/descending`, `seeded:11/interleaved:6`, 12 launches / 4,480 words). Flattening `z` (`rz -> 0`) is rejected in both encoding (32 `uint2.x` word mismatches) and delivery (`0x5A -> 0x0F`, 32 word mismatches = 128 bytes across `{0, 2, 4, 6}`).

## Hardware Evidence Status

| Expectation | Status | Retained GB10 evidence |
|---|---|---|
| `2x2x2` x-major 3D rank mapping (`rank = rx + 2*(ry + 2*rz)`) | **GB10-backed** | `tests/cluster/gb10.json` (`k_place`, `k_exchange`), `tests/cluster_peer_mapping/` |
| Dynamic shared-memory multicast encoding (`rank * 16 MiB + 0x400 + offset`) | **GB10-backed** | `tests/cluster/gb10.json` (`k_place`, `k_multicast`), `tests/cluster_multicast_2x2x1_probe/gb10.txt` (job 662) |
| Sparse-mask multicast delivery preserving untouched peers | **GB10-backed (2D `2x2x1`)** | `tests/cluster_multicast_2x2x1_probe/gb10.txt` (job 662) |
| Cross-`z`-plane sparse masks (`0x5A`, `0xA5`) on `2x2x2` (`SIZE = 8`) | **GB10-backed (job 689)** | `tests/cluster_multicast_2x2x2_zplanes/gb10.txt` (2 identical runs, 1,120/1,120 words bit-exact vs `frozen_ref.txt`, SHA-256 `012fea12a597352e5e359983429bcbec6eaa6d207a626f75798e69e0904efcea`) |
| `z`-flattening controls (`rz -> 0` in encoding and delivery) | **CPU fault control** | Rejects 32 encode words and 32 delivery words (128 bytes) across `{0, 2, 4, 6}` |
