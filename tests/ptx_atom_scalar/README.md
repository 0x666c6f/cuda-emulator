# `PTX-ATOM-SCALAR-01`: PTX ISA 9.5 `sm_121a` Plain Integer Scalar `atom` & `red` Parity

Verifies all **126** `ptxas --gpu-name sm_121a`-accepted PTX ISA 9.5 Section 9.7.12 plain integer scalar `atom` (69) and `red` (57) forms across `{global, shared, shared::cta}` in `emu/ptx_atom_scalar.h` and `tools/inline_ptx.py`. Strictly disjoint from Frontier Inference's `.b128` (`EMU-PTX-ATOMIC-01`) and float `add` (`EMU-PTX-ATOMIC-ADD-01`).

## Per-Form Provenance (`per_form_map.json`)
- **126 accepted** (`ptxas --gpu-name sm_121a`), **198 rejected** (fail-closed at translation).
- **Per-form GB10 oracle (`gb10_golden.bin`, `gpuq` gate 1070, 2 consecutive runs):** **64,656 bytes** (32 threads x 126 dedicated `Rec128{old_val, new_val}` slots + 9 contended multi-lane reduction/CAS-loop slots, zero hash folding), bit-identical SHA-256 `f3518a4853d1dc05248f20b82622632de5c96b7a2c1bd4e1ead677bf33e558f1`.
- **Controls:** 3 block schedules (`forward`, `reverse`, `interleaved`), 198/198 invalid op/type combos rejected, 2 runtime traps (`--null-global`, `--misaligned-u64`), and 6 planted negative controls (signed/unsigned `min`/`max`, `inc`/`dec` wraparound, `cas` compare, `red.and`->`or`, contended CAS-loop delta).
