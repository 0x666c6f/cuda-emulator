# Relocated Installed BF16x2 NaN Classification Check

Verifies packed BF16x2 (`__nv_bfloat162`) NaN classification (`__hisnan2` and
scalar `__hisnan` per lane) across 14 mixed finite, signed-zero, infinity, and
quiet/signaling NaN pairs from a relocated
`find_package(cuda_emulator CONFIG REQUIRED)` installation, in both default and
`CUDA_EMU_ENABLE_VECTORS` builds (keeping FP16x2 and arithmetic submissions
separate).

`check.cpp` compares exact 4-byte storage, low/high 16-bit lane predicate words
(`0x3F80` for NaN, `0x0000` for non-NaN), and scalar lane booleans against
`golden.json`, which records a CPU-first toolkit host reference captured from
local CUDA 13.5.1 (13.5.79) host `cuda_bf16.h`
(`evidence_kind: toolkit_host_reference`), distinct from GB10 hardware captures.

Two negative controls mutate the disposable relocated `fp16_family.h` (swapping
the low and high lanes in `__hisnan2`, and dropping the high-lane predicate) and
verify both faults are detected.

GB10 parity: `gb10.cu` runs the same cases in one kernel and prints the same lines.
Built with CUDA 13.5.1 `nvcc -std=c++17 -arch=sm_121a` and run on GB10, its output
has SHA-256 `75f2806171d634f86f23ab8c94e2528eb5e4d6d3bfb45d7990afd3e1b3c3c19f`, the same `output_sha256` that `golden.json` records, so the
replay is bit-exact against the hardware.
