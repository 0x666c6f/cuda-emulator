# Integer and binary matrix multiply

Include `mma_int.h` explicitly (outside API 1). All nine instructions capture
their operands before writing `D`, so `D` may alias `C`, and require all 32 lanes
with aligned non-null fragment pointers inside a running fiber:

- `m16n8k32.row.col.s32.{u8.s8, s8.u8, u8.u8}.s32`: `emu::mma_int::{u8s8, s8u8, u8u8}`
- `m16n8k64.row.col.s32.{s4.s4, u4.s4, s4.u4, u4.u4}.s32`: `emu::mma_int::{s4s4, u4s4, s4u4, u4u4}`
- `m16n8k256.row.col.s32.b1.b1.{xor, and}.popc`: `emu::mma_int::{bmma_xor, bmma_and}`

Accumulation is wrapping modulo `2^32` for the base nine instructions. Optional `.satfinite` forms (`s8s8_sat`, `u8s8_sat`, `s8u8_sat`, `u8u8_sat`, `s4s4_sat`, `u4s4_sat`, `s4u4_sat`, `u4u4_sat`) clamp signed `int32_t` results to `[INT32_MIN, INT32_MAX]` in two sequential `K/2` passes (`2 x K=16` for `m16n8k32`, `2 x K=32` for `m16n8k64`), verified against `sm89_sat.txt`. `sp_s8_k64` implements 2:4 structured sparse `m16n8k64.s8.s8` (`psel=0x0`, verified against `sm89_sp_s8.txt`).

`sm89.txt` holds real RTX 4060 Ti (`sm_89`) captures across all nine wrapping operations (128 output words each, verified bit-for-bit).
