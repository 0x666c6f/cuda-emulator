# PTX-ATOM-F64-01: `.global`/`.shared`/`.shared::cta` Double-Precision `atom`/`red` `.add.f64` (`sm_121a`)

Non-aliased per-form GB10 (`sm_121a`) and CPU emulator differential verification for all **114** unowned `ptxas sm_121a`-accepted PTX ISA 9.5 Section 9.7.12 `.global`, `.shared`, and `.shared::cta` double-precision `atom`/`red` `.add.f64` forms (`75` `atom` + `39` `red`, plain and `{relaxed,acquire,release,acq_rel}.{cta,gpu,sys}` in both modifier orders).

## Denominator & Empirical GB10 NaN Finding
- **114 accepted forms:** `atom` (25 each for `.global`, `.shared`, `.shared::cta` = 75) + `red` (13 each for `.global`, `.shared`, `.shared::cta` = 39).
- **48 fail-closed rejected forms:** 12 `{atom,red}.{global,shared,shared::cta}.{min,max}.f64` + 36 `red.{acquire,acq_rel}` forms (both modifier orders).
- **Verified GB10 `sm_121a` IEEE-754 FP64 NaN semantics (identical in `.global` and `.shared`):**
  - Input NaN preserves its exact payload (quietened): `0x7ff8000000000123 + 1.5 -> 0x7ff8000000000123`.
  - Fresh NaN (`+Inf + (-Inf)`) produces negative canonical quiet NaN `0xfff8000000000000` (explicitly implemented in `emu/ptx_atom_f64.h` so ARM64 and x86_64 hosts match GB10 bit-for-bit).
  - Subnormals do not flush to zero, `-0.0 + (-0.0) == -0.0`, `-0.0 + (+0.0) == +0.0`, and RN tie-to-even matches bit-for-bit.

## Hardware Golden & Controls
- **GB10 `gpuq` job 1170 (2 consecutive runs, bit-identical):** **61,440 bytes** (32 threads x 120 non-aliased 16-byte `Rec128` slots, zero hash folding), SHA-256 `ad807ad26b4856fd4f8cff6a54624b0845536940e3b124ac31222e3584be5709`.
- **Contended & CTA-handoff slots (`114..119`):** 32-lane contended `atom.global.add.f64`, `atom.shared.add.f64`, `red.shared::cta.add.f64`, `red.global.add.f64`, plus `.shared` and `.global` CTA `release`/`acquire` peer handoffs.
- **Negative controls:** 3 block orders (`ascending`, `descending`, `seeded:7`), 48/48 invalid forms refused, 6/6 runtime traps (`--null-global`, `--misaligned-global`, `--misaligned-shared`, `--oob-shared`, `--global-on-shared`, `--global-on-const`), 5/5 planted faults caught (`fresh_nan_sign_flipped`, `nan_payload_clobbered`, `f64_sub_instead_of_add`, `f64_return_new_instead_of_old`, `allow_global_on_shared`).

## Scope & Ordering Honesty
- Plain and `.relaxed` forms verify IEEE-754 FP64 atomic RMW semantics and address-space isolation.
- `.cta` `.acquire`/`.release`/`.acq_rel` forms verify CTA-level publication (slots 118 & 119).
- Single-GPU `.gpu` and `.sys` scopes are explicitly classified as `single_gpu_scope_unfalsifiable` in `per_form_map.json`.
