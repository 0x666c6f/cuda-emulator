# Integer and binary matrix multiply

Include `mma_int.h` explicitly (outside API 1). All nine instructions capture
their operands before writing `D`, so `D` may alias `C`, and require all 32 lanes
with aligned non-null fragment pointers inside a running fiber:

- `m16n8k32.row.col.s32.{u8.s8, s8.u8, u8.u8}.s32`: `emu::mma_int::{u8s8, s8u8, u8u8}`
- `m16n8k64.row.col.s32.{s4.s4, u4.s4, s4.u4, u4.u4}.s32`: `emu::mma_int::{s4s4, u4s4, s4u4, u4u4}`
- `m16n8k256.row.col.s32.b1.b1.{xor, and}.popc`: `emu::mma_int::{bmma_xor, bmma_and}`

Accumulation is wrapping modulo `2^32` for the base nine instructions. Optional `.satfinite` forms (`s8s8_sat`, `u8s8_sat`, `s8u8_sat`, `u8u8_sat`, `s4s4_sat`, `u4s4_sat`, `s4u4_sat`, `u4u4_sat`) clamp signed `int32_t` results to `[INT32_MIN, INT32_MAX]` in two sequential `K/2` passes (`2 x K=16` for `m16n8k32`, `2 x K=32` for `m16n8k64`), verified against `sm89_sat.txt`. `sp_s8_k64` implements 2:4 structured sparse `m16n8k64.s8.s8` (`psel=0x0`, verified against `sm89_sp_s8.txt`).

`sm89.txt` holds real RTX 4060 Ti (`sm_89`) captures across all nine wrapping operations (128 output words each, verified bit-for-bit).

`sm89_layer1.txt` holds 46 additional verified `sm_89` captures (4x `compute-sanitizer` clean):

- `m16n8k64` 2:4 sparse `s8`/`u8` (all 4 sign pairs, wrap + `.satfinite` `2 x K=32` passes, `psel == 0`).
- `m16n8k128` 2:4 **byte-pair** sparse `s4`/`u4` (all 4 sign pairs, wrap + `.satfinite` `2 x K=64` passes, `psel == 0`).
- Shorter `m16n8k32` (`sp_s8_k32`, `sp_s8_sat_k32`) and `m16n8k64` (`sp_s4_k64`, `sp_s4_sat_k64`) sparse shapes (`psel` in `0..1`, single pass).
- Dense single-pass shapes: `m16n8k16` (`s8`/`u8`, wrap + `.satfinite`), `m16n8k32` (`s4`/`u4`, wrap + `.satfinite`), `m8n8k16` (`s8`/`u8`, wrap + `.satfinite`), `m8n8k32` (`s4`/`u4`, wrap + `.satfinite`), and `m8n8k128.b1.{xor,and}`.

`sm89_layer1_extra.txt` covers all 22 remaining `.satfinite` and short-sparse sign combinations (`k16_{u8s8,s8u8}_sat`, `k32_{u4s4,s4u4}_sat`, `m8_k16_{u8s8,s8u8,u8u8}_sat`, `m8_k32_{u4s4,s4u4,u4u4}_sat`, `sp_{u8s8,s8u8,u8u8}[_sat]_k32`, `sp_{u4s4,s4u4,u4u4}[_sat]_k64`), all verified with `D == C` aliasing, `0x0`-poisoned unselected `psel` metadata lanes, and `0 diff`. Edges check all 128 output words (64 for `m8`), `sp_s8s8_sat_k64` (`2 x K=32`), `sp_s4s4_sat_k128` (`2 x K=64`), and single-pass `sp_s8_sat_k32`/`sp_s4_sat_k64`/`m8_k16_s8s8_sat`/`m8_k32_s4s4_sat` boundaries (`+INT32_MAX` and `INT32_MIN`). `sm89_layer1_b1.txt` adds real `sm_89` captures for `BMMA.168128.{XOR,AND}.POPC` (`k128_b1_xor`, `k128_b1_and`, `0 diff`). `rule` runs wrong-model discriminators directly on `sm89_sat.txt` and `sm89_layer1.txt` (proving wrapping mod `2^32`, `1xK` single-pass, and `1:1` non-bytepair indexing all produce `> 0 diff`). `places` verifies exact small integers across all `16 x 8` (`8 x 8` for `m8n8`) outputs, all `12` ordered 2:4 metadata pairs, and all valid `psel` values (`0..1`/`0`) across every sparse, short, and `b1` shape. Duplicate `{0,0}` metadata on `sm_89` returned `30` (`sp_s8_k64`) and `21` (`sp_s4_k128`); the emulator rejects `i0 == i1` fail-closed. `compat` covers warp 0/1 and 2 blocks (incl. `k128_b1_{xor,and}`); abort tests cover calls outside a running fiber (`!B.cur || B.cur->state != RUN`), null/unaligned fragments, divergent 31/32-lane warps, lane-disagreeing/out-of-range `psel`, and duplicate 2:4 metadata (including lane-31 `sp_s4s4_k128`).

`sm_89` / `ptxas 13.5` selector/encoding notes: `sp_*_k64` (`s8`/`u8`) and `sp_*_k128` (`s4`/`u4`) only support `psel == 0`; `sp_*_k32` (`s8`/`u8`) and `sp_*_k64` (`s4`/`u4`) support `psel` in `0..1`. Note that `s4`/`u4` sparse 2:4 metadata selects **byte pairs** (two nibbles per index), not individual nibbles.
