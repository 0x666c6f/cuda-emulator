# Ada Lovelace (`sm_89`) Tensor Core model

`emu/mma_ada.h` adds the accumulation and rounding behavior measured on an NVIDIA GeForce RTX 4060 Ti (`sm_89`, CUDA 13.5) alongside `emu/mma_gb10.h`:

| Instruction | Sub-passes | `kFrac` | Output bits | Rounding | Product exponent |
| --- | --- | ---: | ---: | --- | --- |
| `m16n8k16.row.col.f32.f16.f16.f32` | `2 x K=8` | `24` | `24` | RTZ / RTZ | unnormalized |
| `m16n8k16.row.col.f32.bf16.bf16.f32` | `2 x K=8` | `24` | `24` | RTZ / RTZ | unnormalized |
| `m16n8k8.row.col.f32.tf32.tf32.f32` | `2 x K=4` | `24` | `24` | RTZ / RTZ (input bits 0..12 truncated) | unnormalized |
| `m16n8k32.row.col.f32.e4m3.e4m3.f32` | `2 x K=16` | `13` | `14` | RTZ / RTZ | unnormalized |
| `m16n8k32.row.col.f32.{e5m2.e5m2,e4m3.e5m2,e5m2.e4m3}.f32` | `2 x K=16` | `13` | `14` | RTZ / RTZ | unnormalized |
| `m16n8k16.row.col.f16.f16.f16.f16` | `2 x K=8` | `24` | FP16 | RNE to FP16 | unnormalized |
| `m16n8k32.row.col.f16.{e4m3,e5m2}.{e4m3,e5m2}.f16` | `2 x K=16` | `13` | FP16 | RNE to FP16 (`Inf` propagates across passes) | unnormalized |
| `mma.sp m16n8k32.f32.f16.f16.f32` (`psel=0x0`) | `2 x K=16` | `24` | `24` | RTZ / RTZ | unnormalized |
| `mma.sp m16n8k64.f32.e4m3.e4m3.f32` (`psel=0x0`) | `2 x K=32` | `13` | `14` | RTZ / RTZ | unnormalized |

`sm89.txt` holds 4 chains x 14 steps (512 FP32 output words per instruction, 1,536 words total) for FP16, BF16 and E4M3. `sm89_tf32.txt` holds 4 chains x 14 steps (512 FP32 output words) for TF32 with randomized low 13 input bits. `sm89_fp8_f16acc.txt` holds 4 chains x 14 steps each for `e5m2`/mixed FP8-to-FP32 (512 words each) and the five FP16-accumulator instructions (256 packed words each). `sm89_sp.txt` holds 2:4 sparse `f16`, `s8`, and `e4m3` captures. `check.cpp` asserts `0` mismatches on every captured word plus:

- Structural proofs separating Ada (`2 x K=8` / `2 x K=4`, `kFrac=24`, `2 x K=16`, 14-bit E4M3 RTZ, TF32 low-13-bit truncation) from GB10 (`sm_121a`).
- Edge behaviors verified directly on RTX 4060 Ti (`sm_89`):
  - Zero products do not participate in `top` (FP16, BF16, E4M3).
  - Subnormal factors keep the unnormalized minimum exponent (`emin`) in `top` (`2^-24 * 1 + 2^-40 -> 0x33800000` on FP16).
  - Subnormal `C` and subnormal products are kept without FTZ (`BF16 2^-127 * 2^-1 -> 0x00200000`).
  - Exact zero results return `+0.0f` (`-0 + -0 -> +0` on all four instructions).
  - `NaN`, `sNaN`, `0 * inf`, and `inf - inf` return `0x7fffffff`.
  - Overflow of `FLT_MAX + 65504^2` (FP16) stays `0x7f7fffff` and `FLT_MAX + 448^2` (E4M3) truncates to `0x7f7ffc00`, while BF16 `bmax * 2 + bmax` overflows to `0x7f800000`.

`sm_80`, `sm_86`, `sm_90a`, and `sm_121a` edge cases outside `sm_89` are not covered here.
