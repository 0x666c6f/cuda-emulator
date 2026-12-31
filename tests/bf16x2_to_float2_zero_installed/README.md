# Relocated Installed BF16x2 to float2 Conversion Check (Signed-Zero and Subnormal Pairs)

Verifies packed BF16x2 (`__nv_bfloat162`) to `float2` widening
(`__bfloat1622float2`, `__low2float`, and `__high2float`) across 16 asymmetric
signed-zero, subnormal, normal-boundary, max-finite, and infinity pairs from a
relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation, in both
default and `CUDA_EMU_ENABLE_VECTORS` builds (keeping FP16x2 and classification
submissions separate).

`check.cpp` compares exact 32-bit IEEE 754 `float` output words against
`golden.json`, which records a CPU-first toolkit host reference captured from
local CUDA 13.5.1 (13.5.79) host `cuda_bf16.h`
(`evidence_kind: toolkit_host_reference`), distinct from GB10 hardware captures.

Two negative controls mutate the disposable relocated `include/cuda_bf16.h`
(swapping low and high lanes in `__bfloat1622float2`, and dropping the `-0.0`
sign bit on the low lane) and verify both faults are detected.
