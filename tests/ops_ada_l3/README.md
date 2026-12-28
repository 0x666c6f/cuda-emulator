# ops_ada_l3

Opt-in header [emu/ops_ada_l3.h](../../emu/ops_ada_l3.h) (outside API 1; zero ABI bump —
`Fiber::tid` and `Block::dims` are already `uint3` and `dim3`) verified against captures from
`NVIDIA GeForce RTX 4060 Ti` (`sm_89`, driver `620.85.02`, CUDA `13.5`). Existing default headers
(`api.h`, `cuda_emu.{h,cpp}`, `cuda_builtins.h`, `ops_ada.h`) are left untouched.

## APIs

| Part | Functions |
| --- | --- |
| A — Warp collectives | `shfl_{sync,up,down,xor}_mask_{u32,u64}`, `shfl_{sync,up,down,xor}_u64_full`, `ballot_sync_mask`, `activemask_of`, `match_{any,all}_sync_{u32,u64}`, `fns` |
| B — Matrix transpose | `movmatrix_m8n8_trans_b16` (fiber `warp_op`) |
| C — `cp.async` & `mbarrier` | `copy_async_srcsize` (`.ca` 4/8/16B, `.cg` 16B), `copies_wait_all_srcsize`, `mbar_{init,arrive,arrive_drop,arrive_nocomp,cp_async_arrive,test_wait,test_wait_parity,pending_count,inval}` |
| D — Atomics & scopes | `atomic_{sub,add,min,max}_{u32,i32}`, `atomic_{xor,exch,cas}_u32`, `atomic_{add,min,max,and,or,xor,exch,cas}_u64`, `atomic_{min,max}_i64`, `atomic_add_f32`, `atomic_add_half2`, `atomic_add_bf162`, `MemScope::{CTA,GPU,SYS}` |
| E — SIMD & named barriers | `dp2a_{lo,hi}_{s32_s32,u32_u32,s32_u32,u32_s32}`, `vabsdiff{u2,s2,u4,s4}`, `vmax{u2,s2,u4,s4}`, `vmin{u2,s2,u4,s4}`, `vset{eq,ne}{2,4}`, `vset{lt,le,gt,ge}{u2,s2,u4,s4}`, `NamedBarrierPool` (`id` `0..15`) |
| F — 3D blocks | `run_grid_3d`, `thread_idx_3d`, `block_dim_3d` |

## Hardware facts measured on `sm_89` (`CUDA 13.5`)

### `ptxas 13.5` rejections on `sm_89`
- `cp.async.cg.shared.global` with `4` or `8` bytes: rejected (`expected to be 16`). Only `.cg` 16B and `.ca` 4/8/16B exist on `sm_89`.
- `mbarrier.arrive.expect_tx.shared.b64`: rejected (`requires .target sm_90 or higher`).
- `bar.sync 16, 32`: rejected (`expected [0..15]`).
- `bar.sync 1, 33`: rejected (`Number of threads participating in barrier must be in multiple of warp size`).
- `bar.sync 1, 0`: **accepted** by `ptxas 13.5` and lowered to `BAR.SYNC.DEFER_BLOCKING 0x1` (all threads in CTA).
- `atom.global.add.noftz.f32` and `atom.shared.add.noftz.f32`: rejected (`Feature 'atom with .noftz and .f32' requires .target sm_90 or higher`).
- `atom.add.bf16x2.global`: rejected (`requires .target sm_90 or higher`). CUDA 13.5 `<cuda_bf16.hpp>` lowers `atomicAdd(__nv_bfloat162*, ...)` to `HFMA2.BF16_V2` + `ATOMG.E.CAS.STRONG.GPU` (global) and `ATOMS.CAS` (shared).
- `atom.shared.sys.add.u32`: **accepted** silently by `ptxas 13.5` and lowered to plain `ATOMS.ADD` (the opt-in emulator keeps a strict fail-closed abort on `SYS` for shared memory).
- `__vabsdiff2` (legacy CUDA name): undefined in CUDA 13.5; use `__vabsdiffs2`/`__vabsdiffu2`/`__vabsdiffs4`/`__vabsdiffu4`.
- `mbarrier.arrive_drop.noComplete.shared.b64` and `mbarrier.pending_count.b64`: **accepted** on `sm_89`.

### Global vs shared `atomicAdd(float*, float)` FTZ split (key `sm_89` difference)
- **Global:** emits **`ATOMG.E.ADD.F32.FTZ.RN.STRONG.{SM,GPU,SYS}`** (or `RED.E.ADD.F32.FTZ.RN.STRONG.{SM,GPU,SYS}` when result is unused) — hardware **FTZ** across all 3 scopes! Verified outputs:
  - `0x00000001 + 0x00000001 -> 0x00000000`
  - `0x00400000 + 0x00400000 -> 0x00000000` (flushed instead of `2^-126`)
  - `0x007FFFFF + 0x00000001 -> 0x00000000`
  - `0x00800000 + 0x00000001 -> 0x00800000`
  - `0x00000001 + 0x00000000 -> 0x00000000`
  - `0x80000001 + 0x00000000 -> 0x00000000` (`+0`, not `-0`)
  - All `qNaN`/`sNaN` and `(-Inf)+(+Inf)` -> `0x7FFFFFFF`; `(-0)+(+0)=+0`; `(-0)+(-0)=-0`.
- **Shared:** emits **`ATOMS.CAST.SPIN`** (software CAS loop with IEEE non-FTZ `FADD`) — **non-FTZ**, preserving subnormals:
  - `0x00000001 + 0x00000001 -> 0x00000002`
  - `0x00400000 + 0x00400000 -> 0x00800000`
  - `0x007FFFFF + 0x00000001 -> 0x00800000`
  - `0x00800000 + 0x00000001 -> 0x00800001`
  - `0x00000001 + 0x00000000 -> 0x00000001`
  - `0x80000001 + 0x00000000 -> 0x80000001`
- **`half2`:** native global `ATOM.E.ADD.F16x2.RN.STRONG.GPU` (non-FTZ); shared uses `HADD2` + `ATOMS.CAST.SPIN` (non-FTZ). Global and shared match bitwise across all 10 probed edge cases (`-0+-0`, `-0++0`, `-sub++0`, `qNaN+1`, `1+qNaN`, `sNaN+1`, `Inf-Inf`, `max+max`, `0x7D007E00+0x7F007F00`, `0x80017C01+0x00017E01` -> `00007fff`).
- **`bf162`:** emulated via `HFMA2.BF16_V2` + `ATOMG.E.CAS.STRONG.GPU` on global and `HFMA2.BF16_V2` + `ATOMS.CAS` on shared (both non-FTZ; global == shared bitwise across all 10 edge cases, `0x00010001 + 0x00010001 -> 0x00020002`, `0x7F818000 + 0x3F800000 -> 0x7FFF0000`, `0x80017F81 + 0x00017FC1 -> 0x00007FFF`).
- **`double` (`atom.global.add.f64`):** non-FTZ (`0x0000000000000001 + 1 = 0x0000000000000002`) and preserved `sNaN` (`1.0 + 0x7FF0000000000001 -> 0x7FF0000000000001`, bit 51 not quieted) in `probe_l3_deep`.
- **Shared `u64`/`i64` atomics:** `atom.shared.{add,min,xor,cas}.u64` and `atom.shared.{min,max}.s64` all execute natively on `sm_89` (`probe_l3_deep`: `uadd=3 umin=3 uxor=ff00000000000000 ucas=42 smin=-10 smax=-1`).
- **Scopes:** `atom.global.cta.add.u32` -> `ATOMG.E.ADD.STRONG.SM`; `.gpu` -> `STRONG.GPU`; `.sys` -> `STRONG.SYS`.

### Warp collectives, `movmatrix`, `cp.async`, `mbarrier`, SIMD, and 3D blocks
- `shfl.sync.{up,down}.b32` mask `delta` by **`31` (`0x1F`), NOT `width - 1`** (`probe_l3_deep`): for `delta=10, width=8`, every lane in `0..15` clamps to self with `p=0` (`l0=100(p0)`, `l2=102(p0)`, `l8=108(p0)`, `l10=110(p0)`).
- `shfl_xor_sync` (`SHFL.BFLY`) exact `sm_89` rule: `maxLane = (lane & ~(width - 1)) | (width - 1)`, `src = lane ^ (laneMask & 31)`. If `src > maxLane`, the lane keeps its own value with **`p=0`** (`l0=100(p0)`, `l15=115(p0)` for `mask=0xFFFFFFFF, laneMask=19, width=16`). If `src <= maxLane`, **`p=1` even when `src` is inactive in `mask`** and the returned value is **`0`** (`l0=0(p1)`, `l2=0(p1)`, `l30=0(p1)` for `mask=0x55555555, laneMask=1, width=32`; `l16=0` for `mask=0xFFFF0000, laneMask=19, width=16`).
- 64-bit shuffles (`probe_l3_bonus`) lower to pairs of `SHFL.{IDX,UP,DOWN,BFLY}` (`w=4,8,16,2`): `SHFL64_IDX w=4` `l0=c0000003d0000003 l3=c0000002d0000002 l4=c0000007d0000007`; `SHFL64_UP w=8` `l0=c0000000d0000000 l1=c0000001d0000001 l2=c0000000d0000000 l10=c0000008d0000008`; `SHFL64_DN w=16` `l0=c0000005d0000005 l11=c000000bd000000b l15=c000000fd000000f l16=c0000015d0000015`; `SHFL64_XOR w=2` `l0=c0000001d0000001 l1=c0000000d0000000 l30=c000001fd000001f`.
- `__match_any_sync` / `__match_all_sync` compare **bitwise** for both 32-bit and 64-bit (`probe_l3_deep`: `+0` and `-0` do not match; distinct NaN payloads produce distinct masks: `l0=000000ff l8=0000ff00 l16=00550000 l17=00aa0000 l24=ff000000`).
- `__fns(mask, base, offset)` returns `0xFFFFFFFF` on miss, `base >= 32`, or `offset == 32`; `offset == 0` tests bit `base`.
- `movmatrix.sync.aligned.m8n8.trans.b16` (`MOVM.16.MT88`): exact bitwise 8x8 transpose (`l0=01000000`, `l1=03000200`, `l4=01010001`, `l31=07070607`), preserving NaN/subnormal/`-0` bit patterns (`l0=00057c01`, `l4=01047fff`).
- `cp.async` with `src-size < bytes` zero-fills `[src_size, bytes)` (`0x00`) and leaves bytes outside `bytes` untouched (`0xA5`). Odd `src-size` values `1`, `7`, and `15` verified on both `.ca` (`20 00`, `30..36 00`, `4e 00`) and `.cg` (`40 00`, `50..56 00`, `6e 00`; `LDGSTS.E.BYPASS.128.ZFILL`). With `src-size == 0`, `src = NULL` is valid on both `.ca` and `.cg` (`ptxas 13.5` emits `!PT` predicate on `LDGSTS.E.128`).
- **`mbarrier` exact `sm_89` SMEM/token encoding** (`probe_l3_deep` + `e_mbar_pending_cnt`): `mbarrier.init [bar], N` writes `lo32 = 0x40000000 - N` (`0x3FFFFFFC` for `N=4`, `0x3FFFFFFF` for `N=1`) and `hi32 = 0x80000000 - N` (`0x7FFFFFFC` for `N=4`). `arrive` returns `tok` with phase parity in **bit 63** and `0x80000000 - remaining` in bits `[62:32]` (`t0=7ffffffc_0be00e00`, `t1_nc=7ffffffd_7ffffffd`, `t2_drop=7fffffff_00000000`, `t3=fffffffd_00000000`, `t4=fffffffe_00000000`, `t5=ffffffff_00000000`; `lo32` is PTX-unspecified opaque bits). `mbarrier.pending_count.b64` lowers to `LOP3 0x7fffffff` + `IADD3 -R0, -0x80000000`. `mbarrier.arrive.noComplete` lowers to `MEMBAR.ALL.CTA` + `ATOMS.ADD [bar+4]`. `cp.async.mbarrier.arrive.noinc` emits `ARRIVES.LDGSTSBAR.64 [URZ]` and completes asynchronously (`before=0` without polling vs `before=1, after=0` under `racecheck` timing).
- `bar.red.{popc.u32,and.pred,or.pred}` with named barriers `(2..4, 32)` verified (`popc=16 and=0 or=1`).
- `compute-sanitizer --tool synccheck` on `sm_89` detects `Missing wait` when threads arrive on an `mbarrier` phase and exit without waiting before `mbarrier.inval`.
- `compute-sanitizer --tool racecheck` observation: cross-warp shared write/read (`k_rc_shared_hazard`) and cross-warp `atomicAdd` + plain read (`k_rc_atomics`, real race between thread `31` `atomicAdd` and thread `32` unsynchronized read of `sh[0]`, caught by static DRF analysis) reported `0` hazards under `racecheck` on this run; `probe_l3_sm89`, `probe_l3_bonus`, `probe_l3_deep`, and `probe_l3_deep2` all passed all 4 sanitizer tools (`memcheck`, `initcheck`, `racecheck`, `synccheck`).
- `cudaDeviceProp` on `RTX 4060 Ti`: `maxThreadsPerBlock=1024`, `maxThreadsDim=(1024,1024,64)`, `maxGridSize=(2147483647,65535,65535)`, `warpSize=32`. Asymmetric non-multiple-of-32 `dim3(5,8,4)=160` (`ORD_3D`) linearizes row-major `x`-fastest with `%laneid = lin % 32` across `y`/`z` boundaries (`l0=00000000 l5=00010005 l31=0006011f l32=00060200 l40=01000008 l159=0307041f`). Non-multiple-of-32 blocks (`dim3(5,3,2)=30`) run on silicon; `run_grid_3d` keeps `emu::run_grid`'s whole-warp requirement (`total % 32 == 0`). Note that PTX `%warpid` (`SR_WARPID`) is the SM hardware warp slot (observed `1`/`2` for `dim3(4,4,4)`), not `lin / 32`.

## Native 3D block note (no ABI bump required)
`Fiber::tid` is already `uint3` and `Block::dims` is already `dim3` in [emu/cuda_emu.h](../../emu/cuda_emu.h). Adding native 3D block support directly in `emu::run_grid` only requires changing the dimension check and `f->tid` initialization in [emu/cuda_emu.cpp](../../emu/cuda_emu.cpp) (`dims.y != 1 || dims.z != 1` and `f->tid = {t, 0, 0}`) — no `Fiber`/`Block` layout change or ABI bump is needed.

## Limits
All captures are `sm_89`-specific (`RTX 4060 Ti`, CUDA `13.5`). Single-threaded fiber execution does not model GPU hardware timing, L2 bypass (`.cg` vs `.ca` cache residency), or cross-block memory ordering for `.cta`/`.gpu`/`.sys`.
