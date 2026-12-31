# Relocated Installed float2 to BF16x2 Overflow-Boundary Check

Verifies `float2` to packed BF16x2 (`__float22bfloat162_rn` and
`__floats2bfloat162_rn`) across 12 asymmetric pairs around the finite-to-infinity
rounding boundary near maximum finite BF16 (`0x7F7F7FFF` -> `0x7F7F` vs
`0x7F7F8000` -> `0x7F80`, `FLT_MAX`, and negative counterparts) from a relocated
`find_package(cuda_emulator CONFIG REQUIRED)` installation, in both default and
`CUDA_EMU_ENABLE_VECTORS` builds (keeping halfway-tie and widening fixtures
separate).

`check.cpp` compares exact 4-byte storage, 32-bit packed words, and low/high
16-bit lane words against `golden.json`, which records a CPU-first toolkit host
reference captured from local CUDA 13.5.1 (13.5.79) host `cuda_bf16.h`
(`evidence_kind: toolkit_host_reference`), distinct from GB10 hardware captures.

Two negative controls mutate the disposable relocated `include/cuda_bf16.h`
(saturating overflowing lanes to `+/-0x7F7F` instead of `+/-Inf`, and swapping
low/high lanes in `__floats2bfloat162_rn`) and verify both faults are detected.
