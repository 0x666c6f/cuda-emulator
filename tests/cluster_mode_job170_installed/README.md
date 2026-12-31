# `cluster_mode_job170_installed`

Standalone CPU-first direct and relocated installed-package replay of retained GB10 job 170 (`tests/cluster_occupancy/gb10.txt`) explicit portable cluster-size modes (`EMU-CLUSTER-MODE-01-INSTALLED-REPLAY`).

- **Audit note:**
  - Existing `tests/cluster_mode_installed/` only checks `width=2` and `width=12` against `tests/cluster/launches.txt` with empty kernels `{}` (no `width=-1` no-cluster-dim cases, no untouched-output sentinel check, and no cross-check against retained job 170 `tests/cluster_occupancy/gb10.txt`).
  - Driver occupancy entry points `cuOccupancyMaxPotentialClusterSize` and `cuOccupancyMaxActiveClusters` in `emu/runtime_core.cpp` (owned by Emu Runtime Launch & Devices) do not yet reject `CU_LAUNCH_ATTRIBUTE_PORTABLE_CLUSTER_SIZE_MODE` (logged in the shared backlog for that lane without editing their file).
- **Covered job-170 cases (`tests/cluster_occupancy/gb10.txt`):**
  - 6 refused explicit portable cluster-size mode launches (`width=-1` and `width=2` x `mode=0, 1, 2`, all `launch=1,1` in job 170): verifies exact driver-580 `cudaErrorInvalidValue` refusal and `mmap`-backed untouched output sentinel (`0x5A5A5A5A`, `callbacks == 0`).
  - Valid width-2 scheduling control (`width=2, mode=-2 => cudaClusterSchedulingPolicyDefault`, `launch=0,0` in job 170): verifies `status == 0`, `callbacks == 4`, `cluster_size == 2`, exact peer-mapped DSMEM output, and untouched trailing guard slots.
  - Mutation control (`installed.py`): mutating `width=-1 mode=0` (`launch=1,1 -> 0,0`) in retained `gb10.txt` is rejected (`rc != 0`) by the relocated installed consumer.
- Kept separate from the geometry rejection request.
