# `cluster_query_rank_installed`

Standalone CPU-first direct and relocated installed-package acceptance fixture for cluster rank queries across single-block fallback (`0x0x0` non-cluster and `1x1x1` explicit single-block cluster) and mixed X/Y boundaries (`2x3x1` portable and `3x4x1` non-portable, `EMU-CLUSTER-INSTALLED-QUERY-RANK-CONSUMER-01`).

- **Audit note:** Outside the queued `cluster_peer_mapping` and `cluster_fence` installed replays, no relocated installed consumer verified single-block fallback (`__clusterDimIsSpecified() == 0` under `0x0x0` vs `1` under `1x1x1` with `__clusterRelativeBlockRank() == 0` and `__cluster_query_shared_rank() == 0`) alongside mixed X/Y boundaries (`2x3x1`, `3x4x1`) against retained GB10 SHA-256 digests.
- **Retained GB10 evidence reused (`tests/cluster/gb10.json`, 5,632 words / 22,528 bytes total):**
  - `place 3x2x2 by 0x0x0` (`768` words, SHA-256 `6097006a093fbec07f624ade629a001c0f2c79f2cffff828166e7f8f044f0fb5`): non-cluster single-block fallback.
  - `place 4x1x1 by 1x1x1` (`256` words, SHA-256 `d7687115c4d34b73d21b6cd4e8a5474ce412d6fb479a74aa8b69356d1947b737`): explicit single-block cluster fallback.
  - `place 4x6x2 by 2x3x1` (`3,072` words, SHA-256 `3ed7b23643338af80aa9df4cadd28699ca1503721a182957e5440b8567b97f3e`): mixed X/Y portable boundary (`SIZE=6`).
  - `place 6x4x1 by 3x4x1` (`1,536` words, SHA-256 `ad490ad7f204d4067437946c8439c799654a0d8b8e74a5f32873be4365227ed5`): mixed X/Y non-portable boundary (`SIZE=12`).
- **Guards & negative controls:**
  - Verifies exact ranks, `__cluster_query_shared_rank` (self, next peer, and `SIZE - 1`), round-trip remapping, and 30 trailing guard words (`o[34..63] == 0`) per block across 4 emulator schedules.
  - Swapped-axis controls: y-major rank formula (`ry + cy * rx`) is detected on both `2x3x1` and `3x4x1` across all 4 schedules.
  - Digest mutation control (`installed.py`): 1-hex-digit mutation in the retained `1x1x1` GB10 digest is rejected (`rc != 0`) by the relocated installed consumer.
- Kept separate from the fence and peer-mapping requests.
