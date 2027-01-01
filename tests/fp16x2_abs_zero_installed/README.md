# Relocated Installed FP16x2 Absolute-Value Check (Signed-Zero and Mixed-Sign Finite Pairs)

Verifies packed FP16x2 (`__half2`) absolute value (`__habs2` and idempotence)
across 14 asymmetric signed-zero, mixed-sign finite, and infinity pairs from a
relocated `find_package(cuda_emulator CONFIG REQUIRED)` installation, in both
default and `CUDA_EMU_ENABLE_VECTORS` builds (keeping negation requests separate).

`check.cpp` compares exact 4-byte storage and low/high 16-bit lane words against
`golden.json`, which records a CPU-first toolkit host reference captured from
local CUDA 13.5.1 (13.5.79) host `cuda_fp16.h`
(`evidence_kind: toolkit_host_reference`), distinct from GB10 hardware captures.

Two negative controls mutate the disposable relocated `fp16_family.h` (preserving
`-0.0` sign bit in `__habs`, and skipping `__habs` on the high lane of `__habs2`)
and verify both faults are detected.

GB10 parity: `gb10.cu` runs the same cases in a kernel, with inputs loaded at run time, and prints the same lines.
Built with CUDA 13.5.1 `nvcc -std=c++17 -arch=sm_121a` and run on GB10, its output
has SHA-256 `15341a13b895cfea313f9dc53cc8ce85c55721451e7a9d1ef0531a80965054c0`, the same `output_sha256` that `golden.json` records, so the
replay is bit-exact against the hardware.
