# `PTX-MEM-ORDER-01`: PTX ISA 9.5 `sm_121a` Memory-Ordered Load/Store Parity

Verifies all **396** `ptxas --gpu-name sm_121a`-accepted PTX ISA 9.5 Section 9.7.8 memory-ordered load/store forms (`ld.{relaxed,acquire}.{cta,gpu,sys}.{global,shared,shared::cta}.*` and `st.{relaxed,release}.{cta,gpu,sys}.{global,shared,shared::cta}.*`) in `emu/ptx_mem_order.h` and `tools/inline_ptx.py`.

## Per-Form Provenance (`per_form_map.json`)
- **396 accepted** (`ptxas --gpu-name sm_121a`), **198 rejected** (`ld.release.*`, `st.acquire.*`, fail-closed at translation).
- **Per-form GB10 oracle (`gb10_golden.bin`, `gpuq` gate 1069, 2 consecutive runs):** **52,224 bytes** (32 threads x 204 dedicated non-aliased `uint64_t` slots: 198 per-form pair slots + 6 cross-lane release/acquire handoff slots, zero hash folding), bit-identical SHA-256 `abe3a2f49f22b7563b466a093448e829cfe65575988e1d426aae3471b149b0a3`.
- **Scope/ordering honesty:** `per_form_map.json` explicitly separates CTA-verified release/acquire handoff (66 `.cta` forms) from single-GPU scope limits on `.gpu`/`.sys` (132 forms: value + CTA handoff verified; cross-CTA/host scope not falsifiable by a single-CTA kernel) and `.relaxed` value-only (198 forms).
- **Controls:** 3 block schedules (`forward`, `reverse`, `interleaved`), 198/198 invalid orderings rejected, 2 runtime traps (`--null-global`, `--misaligned`), and 6 planted negative controls.
