# Surface + Array Copy Installed-Consumer Fixture

Standalone installed-consumer fixture (`surface_array_interop_installed`) verifying all three `cudaMemcpy3D` array copy directions (H2D upload, D2H readback, and D2D array-to-array copy) together with public `emu::Surface` reads and writes against retained GB10 captures.

## Retained GB10 Captures & Controls

| Direction | GB10 Capture | Valid Cases | Exact Bytes & SHA-256 | Stride / Offset Control |
| --- | --- | --- | --- | --- |
| **H2D upload -> surface read** | `captures/job383_h2d.bin.xz.b64` | 35 (7 layouts x 5 widths) + 105 OOB | 34,658 B (`b403adb4847b75b6...`) | `src_pitch - 1` (`h2d_bad_pitch`) |
| **Surface write -> D2H readback** | `captures/job367_d2h.bin.xz.b64` | 35 (7 layouts x 5 widths) + 105 OOB + 105 zero-ext | 55,157 B (`8803c33efd30b4ec...`) | `dst_pitch - 1` (`d2h_bad_pitch`) |
| **D2D copy -> surface read** | `captures/job415_d2d.bin.xz.b64` | 35 (7 layouts x 5 widths) | 34,658 B (`b78878b335e5d55e...`) | `srcPos.x + 1` (`d2d_bad_offset`) |

All three directions must agree bit for bit (105/105 valid cases, 124,473/124,473 bytes) and all three stride/offset controls must be detected.

## Surface-Binding Staging Still Needed

Public `cudaMalloc3DArray`, `cudaFreeArray`, and `cudaMemcpy3D` match GB10 across H2D, D2H, and D2D with original CUDA 13.5 parameters. Two surface-binding pieces still require public staging in this consumer:

1. **Runtime surface-object APIs absent:** `cudaCreateSurfaceObject`, `cudaDestroySurfaceObject`, and `cudaGetSurfaceObjectResourceDesc` are not yet implemented on `main`.
2. **Opaque `cudaArray_t` storage:** `struct cudaArray` is opaque in `emu/texture.cpp` with no direct `cudaArray_t` -> `emu::Surface` binding yet:
   - The H2D and D2D consumers stage array contents into a packed host buffer via public D2H `cudaMemcpy3D` before constructing `emu::Surface` and invoking both `surf*read` forms (pointer-out and return-value).
   - The D2H consumer writes into a packed host buffer via `emu::Surface` (using both default-mode and explicit-mode `surf*write`) and stages it into `cudaMalloc3DArray` via public H2D `cudaMemcpy3D` before running the pitched D2H readback.
3. **External array-backing guards:** Public `cudaMalloc3DArray` owns its internal buffer, so external prefix/suffix guard checks around array storage remain adapter-only.
