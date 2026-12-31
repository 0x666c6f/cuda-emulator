# PTX-GENERIC-LDST-01: Plain & `.volatile` Generic `ld`/`st` + Pointer Provenance (`sm_121a`)

Non-aliased per-form GB10 (`sm_121a`) and CPU emulator differential verification for all **188** legal PTX ISA 9.5 Section 9.7.8 plain and `.volatile` generic load/store forms (`ld[.volatile][.{v2,v4,v8}].*` and `st[.volatile][.{v2,v4,v8}].*`), including Blackwell 256-bit `.v4.{b64,u64,s64,f64}` and `.v8.{b32,u32,s32,f32}`, plus generic-vs-specific pointer provenance across global, shared, local, and read-only constant/parameter address spaces.

## Denominator & `ptxas 13.5` Empirical Finding
- **Cartesian grid probed:** `{ld, st} x {"", .volatile} x {"", .v2, .v4, .v8} x 15 types` = **240** forms.
- **188 legal accepted forms:** `{ld, st} x {"", .volatile} x {scalar(15), .v2(14), .v4(14), .v8.{b32,u32,s32,f32}(4)}`.
- **52 fail-closed rejected forms:**
  - **34** rejected directly by `ptxas --gpu-name sm_121a` (`{v2,v4}.b128`, `ld[.volatile].v8.{b16,u16,s16}`, `{ld,st}[.volatile].v8.{b64,u64,s64,f64,b128}`).
  - **18** illegal PTX ISA 9.5 forms (`{ld,st}[.volatile].v8.{b8,u8,s8}` and `st[.volatile].v8.{b16,u16,s16}`) where `ptxas 13.5` fails to reject at parse time and then either crashes with `(C7907) Internal compiler error` or silently emits broken SASS (dropping 7 of 8 elements on `st.v8.*16`, duplicating byte 0 and zeroing lanes 3 & 6 on `.v8.*8`). Per fail-closed rules, all 18 are rejected at translation.

## Hardware Golden & Controls
- **GB10 `gpuq` job 1140 (2 consecutive runs, bit-identical):** **102,400 bytes** (32 threads x 100 non-aliased 32-byte `Rec256` slots, zero hash folding), SHA-256 `ab109e3e3cc48d51b0babf173eac3f439e744e80223404d89592bdbf7a3ea075`.
- **Provenance & generic-vs-specific slots (`94..99`):**
  - Slot 94: global `cvta.to.global.u64` -> `cvta.global.u64` + `isspacep` bitmask + generic `st.u64`/`ld.u64`.
  - Slot 95: shared `cvta.to.shared.u64` -> `cvta.shared.u64` + `isspacep` + cross-lane `.volatile` peer handoff across `__syncthreads()`.
  - Slot 96: shared plain generic `.v4.u32` cross-lane handoff across `__syncthreads()`.
  - Slot 97: local `cvta.to.local.u64` -> `cvta.local.u64` + `isspacep` + per-lane thread-private stack isolation across `__syncthreads()`.
  - Slot 98: `__constant__` read-only generic `ld.v2.u64` + `ld.b128` + `isspacep.const`.
  - Slot 99: generic-vs-C++ cross-space aliasing check in shared and global memory.
- **Negative controls:** 3 block orders (`ascending`, `descending`, `seeded:7`), 52/52 invalid forms rejected fail-closed, 8/8 runtime traps (`--null-ptr`, `--misaligned-v4`, `--misaligned-b128`, `--misaligned-256`, `--write-const`, `--write-param`, `--oob-bound`, `--oob-shared`), 6/6 planted semantic faults caught.

## Scope & Ordering Honesty
- Plain generic `ld`/`st` forms verify value, width, sign-extension, NaN-payload preservation, alignment, and address-space provenance; they do not claim cross-CTA weak-memory ordering.
- `.volatile` generic forms verify cross-lane visibility within a CTA (slot 95) and per-lane local isolation (slot 97); single-GPU tests do not claim multi-GPU or host-concurrent `.sys` visibility.

## Refusals kept from main
These forms are lowered through `emu/ptx_generic_ldst.h`, which keeps the refusals of main's own generic accesses for them: an access outside a running lane, and a store that touches the read-only weights, stop with a diagnostic. A generic load also reports its address and value through `polled()`, as main's generic loads do, so a lane that spins on a generic load yields to the other lanes.
