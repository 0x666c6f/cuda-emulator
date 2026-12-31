# `PTX-LOCAL-LDST-01`: PTX ISA 9.5 `sm_121a` Plain & `.volatile` Local-Memory Scalar & Vector Load/Store Parity

Verifies all **156** `ptxas --gpu-name sm_121a`-accepted PTX ISA 9.5 Section 9.7.8 plain (78) and `.volatile` (78) local-memory scalar, `.v2`, `.v4`, and `.b128` load/store forms in `emu/ptx_local_ldst.h` and `tools/inline_ptx.py`, with thread-private stack isolation enforced via `emu::from_local`.

## Per-Form Provenance (`per_form_map.json`)
- **156 accepted** (`ptxas --gpu-name sm_121a`), **24 rejected** (>128-bit vector forms, fail-closed at translation).
- **Per-form GB10 oracle (`gb10_golden.bin`, `gpuq` gate 1110, 2 consecutive runs):** **40,960 bytes** (32 threads x 80 dedicated non-aliased 16-byte `Rec128` slots: 78 per-form pair slots + 2 per-lane isolation slots across `__syncthreads()`, zero hash folding), bit-identical SHA-256 `88fd7e1f9f4d378e01f2bf212471310333dadaf60a24f4039250b2a2c5e6d134`.
- **Controls:** 3 block schedules (`forward`, `reverse`, `interleaved`), 24/24 invalid >128-bit forms rejected, 3 runtime traps (`--non-local-global`, `--misaligned-v4`, `--misaligned-b128`), and 5 planted negative controls.
