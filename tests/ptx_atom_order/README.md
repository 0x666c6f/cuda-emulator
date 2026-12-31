# `PTX-ATOM-ORDER-01`: PTX ISA 9.5 `sm_121a` Memory-Ordered & Scoped Integer Scalar `atom` & `red` Parity

Verifies all **1,170** `ptxas --gpu-name sm_121a`-accepted PTX ISA 9.5 Section 9.7.12 memory-ordered/scoped integer scalar `atom` (828) and `red` (342) forms across `{global, shared, shared::cta}` in `emu/ptx_atom_order.h` and `tools/inline_ptx.py`. Strictly disjoint from `PTX-ATOM-SCALAR-01` (#636), Frontier Inference's `.b128`/float `add`, Fleet Ops' 4 reserved families, `#612`, and `#622`.

## Per-Form Provenance (`per_form_map.json`)
- **1,170 accepted** (`ptxas --gpu-name sm_121a`), **342 rejected** illegal `red.{acquire,acq_rel}.*` orderings (fail-closed at translation).
- **Per-form GB10 oracle (`gb10_golden.bin`, `gpuq` gate 1080, 2 consecutive runs):** **299,712 bytes** (16 lanes x 1,170 dedicated `Rec128{old_val, new_val}` slots + 12 cross-lane ordering & 32-lane contended reduction/CAS-loop slots, zero hash folding), bit-identical SHA-256 `14f3155beff4c1ec33cb9442dee6d3ca354e2aa28b82d77a63521b8b17d72157`.
- **Explicit claim-limit breakdown:** **264** `.cta` ordered forms verified via cross-lane release/acquire & `acq_rel` handoff, **528** `.gpu`/`.sys` ordered forms honestly classified as single-GPU scope-unfalsifiable beyond CTA (value + CTA handoff verified), and **378** `.relaxed` forms classified as value-only.
- **Controls:** 3 block schedules (`forward`, `reverse`, `interleaved`), 342/342 illegal `red` orderings rejected, 2 runtime traps (`--null-global`, `--misaligned-u64`), and 6 planted negative controls.
