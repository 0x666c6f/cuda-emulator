# Relocated Installed BF16x2 Absolute-Value Check (Signed-Zero and Mixed-Sign Finite Pairs)

Verifies packed BF16x2 (`__nv_bfloat162`) absolute value (`__habs2` and
idempotence) across 14 asymmetric signed-zero, mixed-sign finite, and infinity
pairs from a relocated `find_package(cuda_emulator CONFIG REQUIRED)`
installation, in both default and `CUDA_EMU_ENABLE_VECTORS` builds (keeping
FP16x2 and negation requests separate).

`check.cpp` compares exact 4-byte storage and low/high 16-bit lane words against
`golden.json`, which records a CPU-first toolkit host reference captured from
local CUDA 13.5.1 (13.5.79) host `cuda_bf16.h`
(`evidence_kind: toolkit_host_reference`), distinct from GB10 hardware captures.

Two negative controls mutate the disposable relocated `fp16_family.h` (preserving
`-0.0` sign bit in `__habs`, and skipping `__habs` on the high lane of `__habs2`)
and verify both faults are detected.
