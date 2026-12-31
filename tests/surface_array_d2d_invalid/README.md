# Invalid & Zero-Extent Device-to-Device Array-Copy Installed-Consumer Fixture

Standalone fixture-only installed-consumer test (`surface_array_d2d_invalid_installed`) replaying all 20 separate-array D2D `cudaMemcpy3D` cases from retained GB10 job 462 (`captures/job462_d2d_invalid.txt`, `sha256=7a21e9ed1515297e...`) against a clean relocated install.

## Coverage

- **Valid baseline (1 case):** `valid-2D-baseline` (`cudaSuccess`, 0 B src writes / 48 B dst writes).
- **Out-of-bounds rejections across all 7 layouts (12 cases):** `src/dst` OOB on `1D`, `2D`, `3D`, `2DLayered`, `Cubemap`, and `CubemapLayered` (`cudaErrorInvalidValue = 1`, 0 B / 0 B).
- **Incompatible element widths (2 cases):** `4B -> 2B` and `2B -> 8B` (`cudaErrorInvalidValue = 1`, 0 B / 0 B).
- **Nonzero unused-axis offsets (2 cases):** `nonzero-dst-y-1D` and `nonzero-src-z-2D` (`cudaErrorInvalidValue = 1`, 0 B / 0 B).
- **Zero-extent no-ops (3 cases):** `zero-width-2D`, `zero-height-2D`, and `zero-depth-3D` (`cudaSuccess = 0`, 0 B / 0 B).
- **Write-on-rejection control (`job462_write_on_reject`):** Must be detected on all 16/16 rejected cases (`dst_writes = 1` vs `0`) in both Debug and Release relocated installs.

Every case compares both source and destination arrays before and after `cudaMemcpy3D` through public `emu::Surface` + `surf*read` snapshots. Production code is not modified.
