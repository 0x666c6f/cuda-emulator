# PTX-CONST-LD-01: Constant-Memory Scalar & Vector `ld.const` (`sm_121a`)

Non-aliased per-form GB10 (`sm_121a`) and CPU emulator differential verification for all **39** `ptxas sm_121a`-accepted PTX ISA 9.5 Section 9.7.8 constant-memory load forms (`ld.const[.{v2,v4}].*`), resolving `.const` state-space addresses through `cvta.to.const.u64` and `Region(Space::constant, ...)`.

## Denominator (`ptxas --gpu-name sm_121a`)
- **39 accepted forms:** scalar (15: `b8..f64, b128`), `.v2` (14: all <= 128-bit), `.v4` (10: `b8..f32`, <= 128-bit).
- **21 fail-closed rejected forms:** 6 >128-bit vector loads (`ld.const.v2.b128`, `ld.const.v4.{b64,u64,s64,f64,b128}`) + 15 illegal `st.const.*` store forms (constant memory is read-only in PTX ISA 9.5).

## Hardware Golden & Controls
- **GB10 `gpuq` job 1190 (2 consecutive runs, bit-identical):** **20,480 bytes** (32 threads x 40 non-aliased 16-byte `Rec128` slots: 39 per-form divergent + 1 uniform broadcast slot, zero hash folding), SHA-256 `842bad33cca214d582cc0064cf767d66f28d850934bcd9d4b2a334e3a98aeb8e`.
- **Negative controls:** 3 block orders (`ascending`, `descending`, `seeded:7`), 21/21 invalid forms refused fail-closed, 5/5 runtime traps (`--unbound`, `--non-const-global`, `--misaligned-v4`, `--misaligned-b128`, `--oob-const`), 5/5 planted semantic faults caught (`s8_sign_ext_broken`, `v2_lane_swap`, `v4_elem_swap`, `f32_snan_canonicalize`, `skip_oob_end_check`).
