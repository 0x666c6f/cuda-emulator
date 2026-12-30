# `cluster_multicast_mask_installed`

Standalone CPU-first direct and relocated installed-package acceptance fixture for non-contiguous cluster multicast masks distinct from `2x2x1` (`#362`) and `2x2x2` cross-Z (`#365`) captures (`EMU-CLUSTER-INSTALLED-MULTICAST-MASK-01`).

- **Audit note:** Existing installed multicast coverage (`cluster_multicast_2x2x1_probe_installed` and `#365` cross-Z) only tested power-of-two `2x2x1` (`0x5`, `0xA`, `0xF`) and `2x2x2` Z-plane masks. Non-power-of-two `3x1x1` (`0x5`, `0x3`, `0x6`) and `5x1x1` (`0x1D`, `0x1B`, `0x17`, `0x0F`, `0x1E`) non-contiguous masks had retained GB10 SHA-256 evidence in `tests/cluster/gb10.json` but no relocated installed consumer replay.
- **Retained GB10 evidence reused (`tests/cluster/gb10.json`, 544 words / 2,176 bytes total):**
  - `multicast, 3 blocks` (`144` words, SHA-256 `81154eee7c8661fa408508efdcf738b7b7a5aadfdd88ea59cc2bf0ce45610e8a`): non-contiguous mask `0x5` (`0b101`) plus `0x3`, `0x6`.
  - `multicast, 5 blocks` (`400` words, SHA-256 `19cfeb94f0aee5edfbd894549c1eae4322818404a4ba24e4dc43c2cca99e00c1`): non-contiguous masks `0x1D` (`0b11101`), `0x1B` (`0b11011`), `0x17` (`0b10111`) plus `0x0F`, `0x1E`.
- **Unselected lanes & negative controls:**
  - Every block verifies exact peer words on all selected lanes and untouched `0xEEEE0000u + idx` sentinels (8 words = 32 bytes) on the unselected lane across 4 emulator schedules.
  - Widened-mask control: widening the mask to `full` (`(1u << n) - 1u`) overwrites all 8 unselected-lane sentinel words on every block (`48` diffs on `3x1x1`, `80` diffs on `5x1x1`) across all 4 schedules.
  - Digest mutation control (`installed.py`): 1-hex-digit mutation in the retained `5x1x1` GB10 digest is rejected (`rc != 0`) by the relocated installed consumer.
