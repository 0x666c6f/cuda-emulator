# Relocated Installed float2 to FP16x2 Overflow-Boundary Check

Verifies `float2` to packed FP16x2 (`__float22half2_rn` and `__floats2half2_rn`)
across 12 asymmetric pairs around the finite-to-infinity rounding boundary near
maximum finite FP16 (`0x477FEFFF` -> `0x7BFF` vs `0x477FF000` -> `0x7C00`,
`65536.0`, `FLT_MAX`, and negative counterparts) from a relocated
`find_package(cuda_emulator CONFIG REQUIRED)` installation, in both default and
`CUDA_EMU_ENABLE_VECTORS` builds (keeping BF16 overflow and FP16 halfway
fixtures separate).

`check.cpp` compares exact 4-byte storage, 32-bit packed words, and low/high
16-bit lane words against `golden.json`, which records a CPU-first toolkit host
reference captured from local CUDA 13.5.1 (13.5.79) host `cuda_fp16.h`
(`evidence_kind: toolkit_host_reference`), distinct from GB10 hardware captures.

Two negative controls mutate the disposable relocated `half.h` (saturating
overflowing lanes to `+/-0x7BFF` instead of `+/-Inf`, and swapping low/high
lanes in `__floats2half2_rn`) and verify both faults are detected.
