# `PTX-SHARED-LDST-01`: PTX ISA 9.5 `sm_121a` Shared-Memory Scalar & Vector Load/Store Parity

Verifies all **312** `ptxas --gpu-name sm_121a`-accepted plain and `.volatile` shared-memory scalar & vector (`.v2`/`.v4`) load/store forms (`ld[.volatile].{shared,shared::cta}[.{v2,v4}].*` and `st[.volatile].{shared,shared::cta}[.{v2,v4}].*`) in `emu/ptx_shared_ldst.h` and `tools/inline_ptx.py`.

## Measured `ptxas --gpu-name sm_121a` Denominator
- **312 accepted forms** (156 plain + 156 `.volatile`), across `{ld, st} × {"", .volatile} × {shared, shared::cta}`:
  - **Scalar (15):** `b8, u8, s8, b16, u16, s16, b32, u32, s32, f32, b64, u64, s64, f64, b128`
  - **`.v2` (14):** `b8, u8, s8, b16, u16, s16, b32, u32, s32, f32, b64, u64, s64, f64`
  - **`.v4` (10):** `b8, u8, s8, b16, u16, s16, b32, u32, s32, f32`
- **48 rejected forms** (`v2.b128`, `v4.{b64,u64,s64,f64,b128}` × 8 combos): fail closed at translation.

## GB10 Hardware Evidence & Controls
- **Golden (`gb10_golden.bin`):** 2 consecutive runs of `run.cu` compiled with `nvcc -O2 -std=c++20 -arch=sm_121a` on GB10 (`gpuq` gate 1048), **2,048 bytes**, bit-identical SHA-256 `fdda402b3c65341f8215dbf1ba9c393629798ee5343a05030f0399172307b518`.
- **Coverage:** 312/312 forms executed across 256 threads (4 blocks × 64 threads), sign/zero-extension into wider registers (`s8`/`s16`/`s32`), signaling NaN preservation (`f32`/`f64`), `.b128` round-trips, cross-lane `.volatile` `shared::cta.v2.u64` handoff across `__syncthreads()`, 3 block schedules (`forward`, `reverse`, `interleaved`), 2 runtime alignment traps (`--misaligned-v4`, `--misaligned-b128`), and 5 planted negative controls.
