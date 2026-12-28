# RTX 4060 Ti (`sm_89`) parity for 0.3.0 / ABI 3

Device profile for all files in this directory only:
- GPU: `NVIDIA GeForce RTX 4060 Ti` (`sm_89`)
- Driver: `620.85.02`
- Toolkit / `ptxas` / `compute-sanitizer`: `CUDA 13.5` (`nvcc -O3 -arch=sm_89`)

Other GPUs, SM architectures, drivers, or toolkit versions must **not** inherit the sanitizer observations
below; record separate profiles in their own `tests/<arch>_abi3/` directory. The emulator core stays
architecture-independent and rejects undefined behavior strictly under the CUDA programming model.

`sm89.txt` and `sm89_ext.txt` hold raw hex outputs. `sm89_observations.txt` holds the tagged per-device
`compute-sanitizer` observations replayed/printed by `sm89_abi3_observations`.

## Clean scenarios (`check.cpp` + `sm89.txt`)

All 6 scenarios passed with `bad=0` on `sm_89` and `0` errors across all 4 `compute-sanitizer` tools
(`memcheck`, `initcheck --initcheck-address-space all`, `racecheck --racecheck-report all`, `synccheck`):

- `iso_dyn`, `iso_stat`, `iso_votes`: 6 blocks with `extern __shared__`, static `__shared__` (`emu::shared_static`), and `__syncthreads_or`.
- `cp_out0`, `cp_out1`: `cp.async.cg` 16 B in groups 0 and 1, `wait_group<1>` then `wait_group<0>`.
- `static_sw`: static `__shared__` ordered with `__syncwarp()`.
- `rounds`: 3-iteration loop using `__syncwarp()`, `__syncthreads()`, and `__syncthreads_or()`.
- `handshake`: 2-block global-memory flag handshake (requires `CUDA_EMU_ACTIVE_BLOCKS=2` in the emulator).
- `overlap_1000`: `g[b] = 1; __syncthreads(); r[b] = g[b ^ 1];` returned `(1, 1)` in `1000/1000` hardware runs (`0x3e8`), impossible sequentially and reproduced by `CUDA_EMU_ACTIVE_BLOCKS=2`.

## Extended clean scenarios (`check_ext.cpp` + `sm89_ext.txt`)

All 13 recorded arrays (`4,488` words) passed with `0` errors across all 4 `compute-sanitizer` tools on `sm_89`:

- `cp_multi_b6`: `grid=6, block=64`, `cp.async.cg` 16 B (emulator runs with `CUDA_EMU_ACTIVE_BLOCKS=3`).
- `cp_ca_4b`, `cp_ca_8b`: `grid=2, block=64`, `cp.async.ca` 4 B and 8 B (emulator runs with `CUDA_EMU_ACTIVE_BLOCKS=2`).
- `geom_128`, `geom_256`, `geom_512`, `geom_1024` (plus `*_votes`): `grid=2`, 2-round loop combining dynamic + static `__shared__`, `__syncwarp()`, `__syncthreads()`, and `__syncthreads_or()` (emulator runs with `CUDA_EMU_ACTIVE_BLOCKS=2`).
- `grid36_atomic`: `grid=36` (> 34 SMs on `sm_89` and > `CUDA_EMU_ACTIVE_BLOCKS=4`), `block=64`, static `__shared__` reduction + global `atomicAdd` ticket counter and total sum.
- `warp_scratch_multi`: `grid=4, block=64`, per-warp scratch slices isolated across `CUDA_EMU_ACTIVE_BLOCKS=2`.

## Buggy scenarios (`check_races.cpp`, linked with `cuda_emulator::races`)

| Case | Raw `sm_89` run | `compute-sanitizer` (`sm_89`, CUDA 13.5) | Emulator `0.3.0 / ABI 3` |
|---|---|---|---|
| `race_cpasync` | `64/64` matched silently | `racecheck --racecheck-report all`: `RC=9`, `257 warnings` | `SIGABRT` (`read` vs `in-flight cp.async` write) |
| `race_static_shfl` | `64/64` matched silently | `racecheck --racecheck-report all`: `RC=9`, `257 warnings` | `SIGABRT` (`read` vs `write`) |
| `syncwarp_sites` | `err=0` | `synccheck`: `RC=0`, `0 errors` (`ptxas 13.5` emits `BSSY` + `CALL.REL.NOINC` thunk) | `SIGABRT` (`lanes of a warp are at different __syncwarp calls`) |
| `syncwarp_round_skip` | `err=0` | `synccheck`: `RC=0`, `0 errors` (`ptxas 13.5` emits `BSSY` + `CALL.REL.NOINC` thunk) | `SIGABRT` (`lanes of a warp are at different rounds of a __syncwarp`) |
| `static_atomic_add` | not asserted | `racecheck --racecheck-report all`: `RC=0`, `0 hazards` | `SIGABRT` (`read`/`atomic`) |
| `static_atomic_max` | not asserted | `racecheck --racecheck-report all`: `RC=0`, `0 hazards` | `SIGABRT` (`read`/`atomic`) |
| `static_memcpy12` | not asserted | `racecheck --racecheck-report all`: `RC=9`, `5 warnings` | `SIGABRT` (`read`/`write`) |
| `static_memset16` | not asserted | `racecheck --racecheck-report all`: `RC=9`, `5 warnings` | `SIGABRT` (`read`/`write`) |
| `static_memcpy64` | not asserted | `racecheck --racecheck-report all`: `RC=9`, `5 warnings` | `SIGABRT` (`read`/`write`) |
| `cpasync_ldmatrix` | not asserted | `racecheck --racecheck-report all`: `RC=9`, `1025 warnings` | `SIGABRT` (`ldmatrix` vs `write`) |
| `syncthreads_round_skip` | not run bare (hang risk) | `synccheck` (`timeout 15`): `RC=9`, `Barrier error detected. Divergent thread(s) in block.` | `SIGABRT` (`threads of a block are at different rounds of a barrier`) |
| `syncthreads_sites` | not run bare (hang risk) | `synccheck` (`timeout 15`): `RC=9`, `Barrier error detected. Divergent thread(s) in block.` | `SIGABRT` (`threads of a block are at different barriers`) |

## Device-specific sanitizer observations (`sm_89` only)

On `NVIDIA GeForce RTX 4060 Ti (sm_89, driver 620.85.02, CUDA 13.5)` specifically:
- `racecheck 13.5` returned `RC=0 (0 hazards)` on same-phase `atomicAdd`/`atomicMax` vs a plain shared read (`static_atomic_add`, `static_atomic_max`). Other GPUs/drivers/toolkits may flag or reorder this hazard differently.
- `synccheck 13.5` returned `RC=0 (0 errors)` on divergent `bar.warp.sync 0xffffffff` (`syncwarp_sites`, `syncwarp_round_skip`) because `ptxas 13.5` emits a `BSSY` + `CALL.REL.NOINC` thunk. Other SM architectures or toolkits can deadlock or abort on those exact kernels.
- On `syncthreads_round_skip` and `syncthreads_sites`, `synccheck 13.5` (`timeout 15`) reported `RC=9` (`Barrier error detected. Divergent thread(s) in block.`), matching the emulator.

These observations are strictly scoped to `sm89_observations.txt` and never disable or weaken emulator checks for any GPU.

## Still outside `sm89_abi3`

- `copy_async` issue-time snapshot (source overwritten after issue) lives in separate PR #152.
- `__shfl_sync`, `__shfl_{down,up,xor}_sync`, standalone `atomic{Add,Or,And,Max}`, and `make_uint4` `sm_89` captures are not yet in `main` (partially covered by PRs #153 / #156).
