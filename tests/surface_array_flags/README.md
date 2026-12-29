# Surface-Capable Array Flags & Channel Descriptors Installed-Consumer Fixture

Standalone fixture-only installed-consumer test (`surface_array_flags_installed`) replaying the 41-row CUDA 13.5 surface-capable array flags and channel descriptor matrix captured on GB10 (job 534) against a clean relocated install.

## Coverage & Separation

- **33 agreed GB10 rows (exact replay required):**
  - 21 scalar & vector channel descriptors (`s8/u8/s16/u16/s32/u32/f32` x `{1, 2, 4}`) on 2D `cudaArraySurfaceLoadStore`
  - 7 surface-capable layout flag combinations (`1D..CubemapLayered`)
  - 1 combined `cudaArraySurfaceLoadStore | cudaArrayTextureGather` (`0x0a`)
  - 4 invalid channel descriptors (`3-comp`, `24-bit`, `mixed 16/32`, `zero` -> `cudaErrorInvalidChannelDescriptor = 20`)
- **8 flagless (`nosurf_*`) rows (create, query, and destroy only; separated from documented contract):**
  - Checked separately from the 33 agreed rows and restricted to `create`, `query` (`cudaGetSurfaceObjectResourceDesc`), and `destroy` only (no surface reads/writes).
  - Records both the empirical GB10 job 534 observation (`create=0, desc=0, destroy=0`) and the documented CUDA 13.5 header contract (`driver_types.h:149`: `doc_create = cudaErrorInvalidValue = 1`).
- **3 fault controls (confirmed on relocated install):**
  - `flags_bad_channel`: corrupted channel bit-width field (caught `1/1`)
  - `flags_bad_status`: corrupted invalid-channel error code (caught `4/4`)
  - `flags_bad_desc`: corrupted resource-descriptor `res.array.array` pointer (caught `29/29`)

## Retained Adapter Boundary

Calls real installed public `cudaMalloc3DArray` and `cudaFreeArray` from `cuda_emulator::cuda_emulator`, paired with a test-local adapter for `cudaArrayGetInfo` / `cudaCreateSurfaceObject` / `cudaGetSurfaceObjectResourceDesc` / `cudaDestroySurfaceObject`. Production semantics are not modified.
