# Surface-Object Lifecycle Contract Installed-Consumer Fixture

Fixture-only installed-consumer test (`surface_object_lifecycle_installed`) replaying the CUDA 13.5 surface-object lifecycle contract captured on GB10 (job 527) across all 7 surface layouts x 5 element widths (35 valid array cases).

## What Is Verified

- **Statuses and defined descriptor fields (`captures/job527_status.txt`):** All 35 cases match GB10 job 527 for `cudaCreateSurfaceObject` (`cudaSuccess`, handle != 0), `cudaGetSurfaceObjectResourceDesc` (`cudaSuccess`, `resType == cudaResourceTypeArray`, `res.array.array == arr`), `cudaDestroySurfaceObject` (`cudaSuccess`), and re-create persistence on the same `cudaArray_t`.
- **Defined surface write/read bytes (`captures/job527_bytes.bin.xz.b64`):** All 34,658 bytes (670 updated subregion cells + 4,920 untouched background neighbors, `sha256=cc16999f407fea9bc7436edb599d3b6e994eca67f21c8274f50a1e8facfb1247`) match GB10 job 527 bit for bit.
- **Fault controls:** Both `cpu_bad_desc` (corrupted descriptor `res.array.array`, failing 35/35 cases) and `cpu_bad_write` (1-bit corrupted surface write) must be detected from the installed consumer in both Debug and Release configurations.

## Separate Sentinel-Padding Observation

`captures/job527_padding.txt` records GB10's handling of sentinel-filled (`0xA5`) padding bytes separately from the defined descriptor fields (`resType` and `res.array.array`): across all 35/35 cases (`sizeof(cudaResourceDesc) == 144`), `cudaGetSurfaceObjectResourceDesc` zeroed all 4 struct alignment gap bytes (`gap_zero=4, gap_sent=0`) and all 128 unused union tail bytes (`tail_zero=128, tail_sent=0`).

## Retained Test-Only Adapter Boundary

This fixture does not modify host runtime (`emu/runtime_core.cpp`, `emu/include/cuda_runtime_api.h`) or texture (`emu/texture.*`) sources. Because `cudaCreateSurfaceObject`, `cudaGetSurfaceObjectResourceDesc`, `cudaDestroySurfaceObject`, and direct opaque `cudaArray_t` -> `emu::Surface` binding are not yet on `main`, `consumer/cpu_fixture.cpp` retains a test-local lifecycle adapter (`local_create_surface_object`, `local_get_surface_desc`, `local_destroy_surface_object`) that bridges public `cudaMalloc3DArray` / `cudaMemcpy3D` / `cudaFreeArray` and public `emu::Surface` / `surf*read` / `surf*write`.
