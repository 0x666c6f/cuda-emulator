# `PTX-GLOBAL-LDST-01`: PTX ISA 9.5 `sm_121a` Plain & `.volatile` Global Scalar, Vector, `.b128` & Blackwell 256-bit Load/Store Parity

Verifies all **172** `ptxas --gpu-name sm_121a`-accepted PTX ISA 9.5 Section 9.7.8 plain and `.volatile` global-memory scalar, `.v2`, `.v4`, `.b128`, and **Blackwell 256-bit** (`.v4.{b64,u64,s64,f64}`) load/store forms (**171** new in `emu/ptx_global_ldst.h` + existing `ld.global.u32` in `LOADS`).

## Per-Form Provenance (`per_form_map.json`)
- **172 accepted** (`ptxas --gpu-name sm_121a`, incl. **16** Blackwell 256-bit forms), **8 rejected** (`{ld,st}[.volatile].global.{v2,v4}.b128`, fail-closed at translation).
- **Per-form GB10 oracle (`gb10_golden.bin`, `gpuq` gate 1091, 2 consecutive runs):** **92,160 bytes** (32 threads x 90 dedicated non-aliased 32-byte `Rec256` slots: 86 per-form pair slots + 4 cross-lane global handoff slots, zero hash folding), bit-identical SHA-256 `ff7abd72deca5ac2745766824525e21b962935ab740d3ea6b8933172217b47e3`.
- **Explicit claim limits:** **86** `.volatile` forms verified for per-form value and CTA cross-lane handoff (cross-CTA/host `.volatile` coherence is not falsifiable by a single-CTA kernel); **86** plain forms verified for per-form value + natural alignment.
- **Controls:** 3 block schedules (`forward`, `reverse`, `interleaved`), 8/8 invalid `.b128` vector forms rejected, 3 runtime traps (`--null-global`, `--misaligned-b128` 16 B, `--misaligned-256bit` 32 B), and 6 planted negative controls.
