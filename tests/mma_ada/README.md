# Ada Lovelace (`sm_89`) Tensor Core model

`emu/mma_ada.h` adds the accumulation and rounding behavior measured on an NVIDIA GeForce RTX 4060 Ti (`sm_89`, CUDA 13.5) alongside `emu/mma_gb10.h`:

| Instruction | Sub-passes | `kFrac` | Output bits | Rounding | Product exponent |
| --- | --- | ---: | ---: | --- | --- |
| `m16n8k16.row.col.f32.f16.f16.f32` (`fp16`) | `2 x K=8` | `24` | `24` | RTZ / RTZ | unnormalized |
| `m16n8k16.row.col.f32.bf16.bf16.f32` (`bf16`) | `2 x K=8` | `24` | `24` | RTZ / RTZ | unnormalized |
| `m16n8k8.row.col.f32.tf32.tf32.f32` (`tf32`) | `2 x K=4` | `24` | `24` | RTZ / RTZ (input bits 0..12 truncated) | unnormalized |
| `m16n8k32.row.col.f32.{e4m3,e5m2}.{e4m3,e5m2}.f32` | `2 x K=16` | `13` | `14` | RTZ / RTZ | unnormalized |
| `m16n8k16.row.col.f16.f16.f16.f16` (`f16_acc`) | `2 x K=8` | `24` | FP16 | RNE to FP16 (per pass, no FP32 drnd) | unnormalized |
| `m16n8k32.row.col.f16.{e4m3,e5m2}.{e4m3,e5m2}.f16` | `2 x K=16` | `13` | FP16 | RNE to FP16 (per pass, `Inf` propagates) | unnormalized |
| `m16n8k8.row.col.f32.{f16,bf16}.f32` (`{fp16,bf16}_k8`) | `1 x K=8` | `24` | `24` | RTZ / RTZ | unnormalized |
| `m16n8k8.row.col.f16.f16.f16.f16` (`fp16_f16_k8`) | `1 x K=8` | `24` | FP16 | RNE to FP16 (no FP32 drnd) | unnormalized |
| `m16n8k4.row.col.f32.tf32.tf32.f32` (`tf32_k4`, `HMMA.1684`) | `1 x K=4` | `24` | `24` | RTZ / RTZ (input bits 0..12 truncated) | unnormalized |
| `m16n8k16.row.col.f32.{e4m3,e5m2}.{e4m3,e5m2}.f32` (`*_k16`, `QMMA.16816`) | `1 x K=16` | `13` | `14` | RTZ / RTZ | unnormalized |
| `m16n8k16.row.col.f16.{e4m3,e5m2}.{e4m3,e5m2}.f16` (`*_f16_k16`, `QMMA.16816`) | `1 x K=16` | `13` | FP16 | RNE to FP16 | unnormalized |
| `mma.sp m16n8k32.f32.{f16,bf16}.f32` (`psel` 0..1) | `2 x K=16` | `24` | `24` | RTZ / RTZ | unnormalized |
| `mma.sp m16n8k32.f16.f16.f16.f16` (`psel` 0..1) | `2 x K=16` | `24` | FP16 | RNE to FP16 (per pass, no FP32 drnd) | unnormalized |
| `mma.sp m16n8k16.f32.tf32.tf32.f32` (`psel` 0..1, 1:2 meta `0x4`/`0xE`) | `2 x K=8` | `24` | `24` | RTZ / RTZ | unnormalized |
| `mma.sp m16n8k64.f32.{e4m3,e5m2}.{e4m3,e5m2}.f32` (`psel` 0) | `2 x K=32` | `13` | `14` | RTZ / RTZ | unnormalized |
| `mma.sp m16n8k16.f32.{f16,bf16}.f32` (`psel` 0..3) | `1 x K=16` | `24` | `24` | RTZ / RTZ | unnormalized |
| `mma.sp m16n8k16.f16.f16.f16.f16` (`psel` 0..3, `HMMA.SP.16816.F16`) | `1 x K=16` | `24` | FP16 | RNE to FP16 (no FP32 drnd) | unnormalized |
| `mma.sp m16n8k8.f32.tf32.tf32.f32` (`psel` 0..3, 1:2 meta `0x4`/`0xE`) | `1 x K=8` | `24` | `24` | RTZ / RTZ | unnormalized |

`ptxas 13.5` / `sm_89` sweep notes (so future contributors do not re-probe):

- **Rejected by `ptxas 13.5`:** `mma.sp m16n8k32.{e4m3,e5m2,e4m3_e5m2}` (`.f32`/`.f16`, any `psel`), `mma.sp m16n8k64.f16.e4m3.e4m3.f16`, `m16n8k8.f16.bf16.bf16.f16`, and `m16n8k16.f32.e4m3.e4m3.f32.satfinite`.
- **Accepted by `ptxas 13.5` but traps `cudaErrorIllegalInstruction (715)` on `sm_89`:** `mma.sp m16n8k32.f32.f16.f16.f32` with `psel=0x2/0x3` (both `.sp` and `.sp::ordered_metadata`).
- **Software-lowered by `ptxas 13.5` (not native Tensor Core):** `m8n8k4.{f16_f32, f16_f16, bf16_f32}` emit `FMUL`/`FFMA`.
- **Exact FP64 (outside `mma_ada.h`):** `m8n8k4.f64` lowers to `DMMA.884` (`2^-111` survives `1.0 - 1.0` cancellation).

`sm89.txt` holds 4 chains x 14 steps (512 FP32 output words per instruction, 1,536 words total) for FP16, BF16 and E4M3. `sm89_tf32.txt` holds 4 chains x 14 steps (512 FP32 output words) for TF32 with randomized low 13 input bits. `sm89_fp8_f16acc.txt` holds 4 chains x 14 steps each for `e5m2`/mixed FP8-to-FP32 (512 words each) and the five FP16-accumulator instructions (256 packed words each). `sm89_sp.txt` holds 2:4 sparse `f16`, `s8`, and `e4m3` captures. `check.cpp` asserts `0` mismatches on every captured word plus:

- Structural proofs separating Ada (`2 x K=8` / `2 x K=4`, `kFrac=24`, `2 x K=16`, 14-bit E4M3 RTZ, TF32 low-13-bit truncation) from GB10 (`sm_121a`).
- Edge behaviors verified directly on RTX 4060 Ti (`sm_89`):
  - Zero products do not participate in `top` (FP16, BF16, E4M3).
  - Subnormal factors keep the unnormalized minimum exponent (`emin`) in `top` (`2^-24 * 1 + 2^-40 -> 0x33800000` on FP16).
  - Subnormal `C` and subnormal products are kept without FTZ (`BF16 2^-127 * 2^-1 -> 0x00200000`).
  - Exact zero results return `+0.0f` (`-0 + -0 -> +0` on all four instructions).
  - `NaN`, `sNaN`, `0 * inf`, and `inf - inf` return `0x7fffffff`.
  - Overflow of `FLT_MAX + 65504^2` (FP16) stays `0x7f7fffff` and `FLT_MAX + 448^2` (E4M3) / `FLT_MAX + 57344^2` (E5M2/mixed) truncates to `0x7f7ffc00`, while BF16 `bmax * 2 + bmax` and TF32 `FLT_MAX + max_tf32 * 2` overflow to `0x7f800000`.
- Layer 1 (`sm89_layer1.txt`, 23 verified `sm_89` sections, 4x `compute-sanitizer` clean):
  - `mma.sp` full selector coverage: `sp_f16_k32`, `sp_f16_f16_k32`, `sp_bf16_k32`, `sp_tf32_k16` (`psel` in `0..1`); `sp_e4m3_k64`, `sp_e5m2_k64`, `sp_e4m3_e5m2_k64`, `sp_e5m2_e4m3_k64` (`psel == 0`); shorter `sp_f16_k16`, `sp_bf16_k16`, `sp_tf32_k8` (`psel` in `0..3`).
  - Note: on `sm_89`, `ptxas 13.5` accepts `psel=0x2/0x3` for `m16n8k32.f16` (f32 acc) but the GPU traps `cudaErrorIllegalInstruction (715)`; the emulator rejects `psel > 1`. FP8 `mma.sp` with `.f16` accumulator is rejected by `ptxas 13.5` on `sm_89`.
  - TF32 `mma.sp` is 1:2 sparse with canonical metadata nibbles `0x4` (slot 0) and `0xE` (slot 1); other nibbles abort in the emulator. Duplicate 2:4 slot indices (`i0 == i1`) also abort (`mma_ada: invalid 2:4 sparse metadata`); on `sm_89` itself, both `.sp` and `.sp::ordered_metadata` returned identical results for `{1,0}` (`44.0f`) and `{0,0}` (`30.0f`).
  - `sm89_layer1_chains.txt` adds 60 real `sm_89` `4 x 14`-step chains across all 12 sparse ops and all 3 `m16n8k8` dense ops (0 diff).
  - Edge checks verified directly on `sm_89` for `e5m2`/mixed FP8 (`f32` acc, incl. unnormalized `emin=-6` on `e4m3_e5m2` and `b5` `Inf`/`NaN`/`sNaN`/`0*Inf`/`Inf-Inf`), all five `.f16`-acc modes (incl. `tie_even`, `65504+15.992->0x7bff`, `65504+16.0->0x7c00`, `1+3*2^-11->0x3c02`, `0+2^-25->0x0000`, `2^-24+2^-25->0x0002`, `b5` edges, and `pass0 +Inf` persistence on `sp_f16_f16_k32`), `tf32` (`subnormal` bit-13 preservation/truncation, `overflow -> +Inf`, `Inf*0`, `Inf-Inf`, `sNaN`, `-qNaN`), `sp_bf16_k32` (`2 x K=16`), `sp_{e5m2,e4m3_e5m2,e5m2_e4m3}_k64` (`2 x K=32`), and dense `m16n8k8.{f16_f32, f16_f16, bf16_f32}` (single `K=8` pass).
  - `sm89_e5m2_cvt.txt` verifies `cvt_e5m2x2_rn_satfinite` (`1,911` boundary cases across exponents `108..146`, subnormals, ties, saturation, `±Inf`, `NaN`) and all `256` `e5m2x2_to_f16x2` byte codes against `sm_89` (`0 diff`).
  - `rule` includes `kFrac=24` vs GB10 `kFrac=25` checks (`4 x 2^-25`) for `sp_f16_k32`, `sp_bf16_k32`, `sp_tf32_k16`, `fp16_k8`, and `bf16_k8`, plus wrong-model discriminators (`RNE` vs `RTZ`, `1xK=16` vs `2xK=8`, `kFrac=25` vs `24`, `24`-bit vs `14`-bit FP8).
  - `layer1` poisons unselected `psel` metadata lanes with invalid duplicate `0x0` to verify selector isolation. `compat` checks warp 0/1 and 2 blocks with dynamic shared memory (interleaved-block and `cuda_emulator::races` integration tests are deferred pending the concurrency/barrier PR).
  - `sm89_layer1_new.txt` adds 44 real `sm_89` chains (`4 x 14` for all 8 `QMMA.16816.{F32,F16}` FP8 modes and `HMMA.1684.F32.TF32`, `2 x 14` for `HMMA.SP.16816.F16` `psel=0..3` with `0x0`-poisoned unselected lanes, `0 diff`). Single-pass boundaries verified on `sm_89` (`e4m3_k16`, `tf32_k4`, `sp_f16_f16_k16`).
  - `oracle` runs an independent Shewchuk-exact FP64 reference (outside `emu/tensor_sum.h`) over `sm89.txt`, `sm89_tf32.txt`, and all 8 modes of `sm89_fp8_f16acc.txt`, proving `0 diff` for the Ada rule and `> 0 diff` for wrong models (`exact RNE`, `exact RTZ`, `1xK` single-pass, GB10 `kFrac=25`, `kFrac=23`, `24`-bit FP8, `kFrac=14/12`, TF32 keep low 13 bits, and `f16_acc` RTZ/1p/`k12`/`k14`). Because FP16 has only a 10-bit mantissa (13 guard bits below `2^-10` for `kFrac=24`), random `f16_f16_f16` captures show `k23=0, k25=0`; `edges()` explicitly closes every narrow-mantissa gap with `sm_89`-verified tie-breaking probes (`probe_narrow_kfrac.cu`, 4x sanitized): `kFrac +/- 1`, no-FP32-double-rounding (`1+3*2^-11-2^-24 -> 0x3c01`), symmetric negative ties, FP16 rounding at every `2xK` pass boundary, subnormal `C` unnormalized `emin=-14` (`f16_acc` pos/neg `2^-38` vs `2^-39`, `e5m2_f16` `k32`/`k16` `2^-27` vs `2^-28`), `e5m2_f16` subnormal tie-even, `±65504±16` overflow, `14`-bit RTZ across all 12 FP8 `.f32`-acc ops, and single-pair `kFrac==24` across all 9 remaining `.f32`-acc ops.
  - `places` verifies exact small integers across all `16 x 8` outputs, all `12` ordered 2:4 metadata pairs, and all valid `psel` values for every Layer 1 `mma_ada` sparse and dense shape. `tf32_all_bad_nibbles` forks and asserts `SIGABRT` on all 14 illegal TF32 nibbles (`!= 0x4, 0xE`).
  - `sp_k32_ord_p2` (`::ordered_metadata` `psel=2` on `m16n8k32.f32.f16.f16.f32`) also compiles under `ptxas 13.5` and traps `rc=715` on `sm_89`. `m8n8k4.{f16,bf16}` are software-lowered to `FMUL`/`FFMA` by `ptxas 13.5`; `DMMA.884` (`m8n8k4.f64`) is exact FP64 (`2^-111` survives `1.0 - 1.0` cancellation) and left outside `mma_ada.h`.
  - Duplicate `{0,0}` 2:4 metadata tested on `sm_89`: `sp_f16_k32` `30.0f`, `sp_e4m3_k64` `15.0f` (`1*5 + 2*5`); emulator rejects `i0 == i1` fail-closed.
  - All entry points (legacy and Layer 1) reject calls outside a running fiber (`!B.cur || B.cur->state != RUN`), null/unaligned fragments, divergent 31/32-lane warps, non-uniform/out-of-range `psel`, and invalid sparse metadata (including lane-31 duplicates).

`sm_80`, `sm_86`, `sm_90a`, and `sm_121a` edge cases outside `sm_89` are not covered here.
