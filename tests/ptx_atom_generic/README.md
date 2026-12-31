# PTX-ATOM-GENERIC-CAS16-01: Plain Generic `atom`/`red` & 16-bit `cas.b16` (`sm_121a`)

Non-aliased per-form GB10 (`sm_121a`) and CPU emulator differential verification for all **94** unowned `ptxas sm_121a`-accepted PTX ISA 9.5 Section 9.7.12 plain generic-address `atom`/`red` forms (44 non-`cas.b16`) and 16-bit `cas.b16` forms (50 generic + `.global`, plain + `{relaxed,acquire,release,acq_rel}.{cta,gpu,sys}` in both modifier orders).

## Denominator (`ptxas --gpu-name sm_121a`)
- **94 accepted forms:**
  - **24** plain generic `atom.*`: `add.{u32,s32,u64,f64}`, `min`/`max.{u32,s32,u64,s64}`, `inc`/`dec.u32`, `and`/`or`/`xor.{b32,b64}`, `exch.{b32,b64}`, `cas.{b32,b64}` (disjoint from `atom.add.f32`, `atom.cas.b128`, `atom.exch.b128` already in `origin/main`).
  - **20** plain generic `red.*`: `add.{u32,s32,u64,f64}`, `min`/`max.{u32,s32,u64,s64}`, `inc`/`dec.u32`, `and`/`or`/`xor.{b32,b64}` (disjoint from `red.add.f32` already in `origin/main`).
  - **50** 16-bit `cas.b16`: generic (25) + `.global` (25) across plain and `{relaxed,acquire,release,acq_rel}.{cta,gpu,sys}` in both `atom.{sem}.{scope}[.global].cas.b16` and `atom.cas.{sem}.{scope}[.global].b16` orders.
- **56 fail-closed rejected forms:**
  - **50** `.shared` / `.shared::cta` `cas.b16` forms rejected by `ptxas sm_121a`.
  - **6** invalid plain generic forms (`{atom,red}.{add.s64,inc.u64,dec.u64}`) rejected by `ptxas sm_121a`.

## Hardware Golden & Controls
- **GB10 `gpuq` job 1157 (2 consecutive runs, bit-identical):** **52,224 bytes** (32 threads x 102 non-aliased 16-byte `Rec128` slots, zero hash folding), SHA-256 `0072ed6f34dd925bf950e0115cdce5b58b82b31750a8a4059764e9081b64b78b`.
- **Subword isolation:** Every one of the 50 `cas.b16` slots executes on `w[1]` inside `{0xbeef, init, 0xcafe, 0xdead}` and records all 4 neighboring 16-bit subwords + `{old, new}`.
- **Contended & provenance slots (`94..101`):** 32-lane contended global `atom.add.u32`, shared generic `atom.add.u32`, shared generic `red.xor.b32` + `red.or.b64`, global `atom.add.f64`, global `atom.acq_rel.cta.cas.b16` CAS loop with adjacent 16-bit guards, shared generic `atom.cas.b32` CAS loop, CTA `release`/`acquire` `.global.cas.b16` peer handoff, and shared generic `atom.min.s64`/`atom.max.s64`.
- **Negative controls:** 3 block orders (`ascending`, `descending`, `seeded:7`), 56/56 invalid forms refused, 7/7 runtime traps (`--null-ptr`, `--misaligned-32`, `--misaligned-16`, `--atom-local`, `--atom-const`, `--cas16-shared`, `--oob-shared`), 6/6 planted semantic faults caught (including `allow_cas16_shared`).

## Scope & Ordering Honesty
- Plain generic `atom`/`red` and `.relaxed` `cas.b16` verify atomic read-modify-write semantics, wrap-around, signed vs unsigned min/max, exact `f64` addition, subword isolation, and global/shared provenance.
- `.cta` `.acquire`/`.release`/`.acq_rel` `cas.b16` verify CTA-level publication and contended CAS loops (slots 98 & 100).
- `.gpu` and `.sys` scopes on a single GB10 are explicitly classified as `single_gpu_scope_unfalsifiable` in `per_form_map.json` and do not claim multi-GPU or host-concurrent ordering proof.
