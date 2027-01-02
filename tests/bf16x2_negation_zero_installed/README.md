# Relocated Installed BF16x2 Negation Check (Signed-Zero and Asymmetric Finite Pairs)

Verifies packed BF16x2 (`__nv_bfloat162`) negation (`__hneg2`, unary `operator-`,
and double negation) across 14 signed-zero, asymmetric finite, and infinity pairs
from a relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation, in
both default and `CUDA_EMU_ENABLE_VECTORS` builds (keeping FP16x2 negation and
BF16x2 const-consumer work separate).

`check.cpp` compares exact 4-byte storage and low/high 16-bit lane words against
`golden.json`, which records a CPU-first toolkit host reference captured from
local CUDA 13.5.1 (13.5.79) host `cuda_bf16.h`
(`evidence_kind: toolkit_host_reference`), distinct from GB10 hardware captures.

Two negative one-lane wrong-sign controls mutate the disposable relocated
`fp16_family.h` so `__hneg2` fails to negate either the high lane or the low
lane and verify both faults are detected.
