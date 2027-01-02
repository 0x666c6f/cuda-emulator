# Relocated Installed BF16x2 Const Consumer Check (Signed-Zero Boundaries)

Verifies `const __nv_bfloat162` class overloads and small-float packed
conversions at signed-zero boundaries (`(+0.0, -0.0)`, `(-0.0, +0.0)`,
`(-0.0, -0.0)`, subnormal/signed-zero neighbors, and small-value pairs) from a
relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation with
`CUDA_EMU_ENABLE_HALF_CLASSES`, in both default and `CUDA_EMU_ENABLE_VECTORS`
builds (keeping FP16x2 and existing cross-TU transport work separate).

Checks exact raw 16-bit lanes across `const __nv_bfloat162` construction from
`const __nv_bfloat162_raw&` and `(const __nv_bfloat16&, const __nv_bfloat16&)`,
`operator __nv_bfloat162_raw() const`, `operator float() const`,
`operator bool() const`, `__low2bfloat16`/`__high2bfloat16`,
`__bfloat1622float2`, round-trip conversions through merged packed classes
(`__nv_fp8x2_e4m3`, `__nv_fp8x2_ue5m3`, `__nv_fp6x2_e2m3`), and free-conversion
round-trips for E5M2x2, E3M2x2, and E2M1x2 via `operator __nv_bfloat162_raw() const`.

`golden.json` records a CPU-first toolkit host reference captured from local
CUDA 13.5.1 (13.5.79) host headers (`evidence_kind: toolkit_host_reference`),
distinct from GB10 hardware captures.

Three negative wrong-lane controls mutate the disposable relocated headers
(`fp16_class.h` and `include/cuda_fp8.h`) and verify that lane swaps in
`operator __nv_bfloat162_raw() const`, `__nv_bfloat162(const __nv_bfloat162_raw&)`,
and `__nv_cvt_fp8x2_to_bf162raw` are detected.
