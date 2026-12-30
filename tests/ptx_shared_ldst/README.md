# `PTX-SHARED-LDST-01`: PTX ISA 9.5 `sm_121a` Shared-Memory Scalar & Vector Load/Store Parity

Verifies all **312** `ptxas --gpu-name sm_121a`-accepted plain and `.volatile` shared-memory scalar & vector (`.v2`/`.v4`) load/store forms (`ld[.volatile].{shared,shared::cta}[.{v2,v4}].*` and `st[.volatile].{shared,shared::cta}[.{v2,v4}].*`) in `emu/ptx_shared_ldst.h` and `tools/inline_ptx.py`.

## Measured `ptxas --gpu-name sm_121a` Denominator & Provenance (`per_form_map.json`)
- **312 accepted forms** (156 plain + 156 `.volatile`), across `{ld, st} × {"", .volatile} × {shared, shared::cta}`:
  - **Scalar (15):** `b8, u8, s8, b16, u16, s16, b32, u32, s32, f32, b64, u64, s64, f64, b128`
  - **`.v2` (14):** `b8, u8, s8, b16, u16, s16, b32, u32, s32, f32, b64, u64, s64, f64`
  - **`.v4` (10):** `b8, u8, s8, b16, u16, s16, b32, u32, s32, f32`
- **48 rejected forms** (`v2.b128`, `v4.{b64,u64,s64,f64,b128}` × 8 combos): fail closed at translation.
- Machine-readable per-form map: `tests/ptx_shared_ldst/per_form_map.json` separates `ptxas_sm121a_accepted` (312), `translated_by_inline_ptx` (312), `executed_in_gb10_kernel` (312), `gb10_per_form_value_oracle` (312, exact non-aliased slot index & byte offset), and `gb10_ordering_evidence` (156 `.volatile` CTA cross-lane verified vs 156 plain value-verified).

## GB10 Hardware Evidence & Controls
- **Per-form golden (`gb10_golden.bin`):** 2 consecutive runs of `run.cu` compiled with `nvcc -O2 -std=c++20 -arch=sm_121a` on GB10 (`gpuq` gate 1067), **81,920 bytes** (32 threads × 160 dedicated 16-byte raw slots: 156 per-form pair slots + 4 cross-lane handoff slots, zero hash folding), bit-identical SHA-256 `7be8673bd353606b4b4c51180c75c50fae9cd3e3a4f525885f2ae4e385f79adc`.
- **Controls:** 3 block schedules (`forward`, `reverse`, `interleaved`), 48/48 >128-bit vector forms rejected fail-closed, 2 runtime alignment traps (`--misaligned-v4`, `--misaligned-b128`), and 6 planted negative controls (sign-extension, `.v2`/`.v4` lane order, `f32` sNaN payload, and `.volatile` `shared` / `shared::cta` cross-lane peer handoff).
