# K13 Q2 head screen zero-activation row tie and overflow subset

[head_zero_ties.py](head_zero_ties.py) runs Sparkplug's K13 Q2 head screen and exact INT4-g32
rescore (`crates/sparkplug-cuda/kernels/k13_screen.cu` + `head_rescore.cuh`) on the standalone CPU
emulator for the zero-activation row tie/overflow subset of
`head_screen::ties_flat_rows_and_wide_margins_take_the_exact_order`. It is a standalone manual
fixture under `tests/head_zero_ties/`: CMake, CTest, `emu/`, `adapters/`, and Sparkplug are not
modified.

## Pinned external source

The kernel and test sources live outside this repository. Pass the clean Sparkplug checkout as
`SPARKPLUG_ROOT`:

| What | Pin |
| --- | --- |
| Sparkplug commit | `eff3b1e192c37b7dc3b488ab34ab483c58a8927a` |
| `crates/sparkplug-cuda/tests/head_screen.rs` Git blob | `1bfc53ccd850390e3941c3c0d79db40aec1c5aac` |
| `crates/sparkplug-cuda/tests/head_screen.rs` SHA-256 | `6224c8d95ecd7d50fd9c2aa20ec5738e0e57bae437da587f4d9564ffc8633ce9` |
| `crates/sparkplug-cuda/kernels/k13_screen.cu` SHA-256 | `17bb93ca61ec2149691b82428ebf91e4ec80dd18158c68dd36ae19ddefb737d5` |
| `crates/sparkplug-cuda/kernels/head_rescore.cuh` SHA-256 | `c7734fb571a7f860e1984fc52021c4c5bd82007042eb685a48cb142ed877dd95` |

`head_zero_ties.py` verifies all 16 pinned source SHA-256 digests, the `head_screen.rs` Git blob
SHA-1, and [adapters/sparkplug/source.sha256](../../adapters/sparkplug/source.sha256) before
compiling anything. It never modifies `SPARKPLUG_ROOT`.

## Included subset

1. **Case 0 (`zero_row_overflow`)**: exact shape and call parameters of
   `Case { acts: Acts::ZeroRow, ..Case::new(16_384, 512, 2, 512, 10.0, 8) }` from
   `head_screen.rs` (`V = 16,384`, `D = 512`, `rows = 2`, `cap = 512`, `margin = 10.0`,
   `min_rank = 16`, `ops = SPK_HEAD_SCREEN | SPK_HEAD_RESCORE`, `row_sel = SPK_ROWS_ALL`,
   `entry_rows = 0`, 1,024 tiles across 18 screen blocks including 4-tile partial block 17,
   `k_rescore_u4` with `ks = 2`).
   - Row 0 has all `+0.0f` BF16 activations. Selected head rows (`3, 7, 15, 255, 511, 512, 1023,
     16320, 16383`) carry all-negative Q2 weights so `approx[0][id]` is `-0.0f` (`0x80000000`) while
     all other head rows yield `+0.0f` (`0x00000000`). All 16,384 rows tie under `order_key`,
     `count[0] = 16,384 > kTMax (4,096)` forces `k_head_order`'s exact slow path, `cand_ids[0]` must
     be `[0, 1, ..., 511]`, `cand_count[0] = 512`, `SPK_CTL_SCREEN_OVERFLOW` is set, and
     `cand_logits[0]` is 512 `+0.0f` values.
   - Row 1 has non-zero BF16 activations with 500 strictly-above winners (including four in partial
     block 17: `16322, 16340, 16360, 16381`) plus a 32-way exact tie crossing rank 511/512; the 12
     lowest tied IDs (`100..1200`) must take slots `500..511` while the 20 higher tied IDs
     (`1300..16375`) are excluded.
2. **Case 1 (`flag_clear_and_tail_control`)**: non-overflowing control (`V = 512`, `D = 512`,
   `rows = 2`, `cap = 512`, `margin = 0.0`, `min_rank = 16`, 1 partial screen block of 32/60 tiles,
   `k_rescore_u4` with `ks = 4`), starting with stale `flags_out = SPK_CTL_SCREEN_OVERFLOW (1)` and
   stale `cand_count = [7; 8]`.
   - Row 0 is all `+0.0f` with exact `n_s == cap == 512` (no overflow; `cand_ids[0] = [0..511]`).
   - Row 1 keeps 16 candidates (`< cap`), so slots `16..511` of `cand_ids[1]` and `cand_logits[1]`
     must remain untouched at the run's fill byte (`0xEE` / `0x11`).
   - `ctl.flags_out` must be cleared from `1` to `0`, `cand_count[2..7]` must stay `7`, and all
     untouched sentinel bytes of `SpkStepCtl` must remain intact.
3. **Malformed-argument refusals (8 controls)**: `RESCORE` without `SCREEN`, `cap = 0`, `cap = 513`,
   `margin = -1.0`, `margin = NaN`, `approx = NULL`, `row_sel = SPK_ROWS_COMMIT`, and 4-byte
   misaligned `q2_params`, each checked for exact error code, non-empty `rt->err`, and zero bytes
   written to guarded outputs or scratch.
4. **Guards and dual fills**: every output buffer (`approx`, `cand_ids`, `cand_logits`, `ctl`) and
   `rt->screen_scratch` is surrounded by 512-byte pre/post canaries initialized to `0xEE` (run A)
   and `0x11` (run B). Both runs are compared against frozen independent Python oracle SHA-256
   digests via [frozen_byte_compare.py](../frozen_byte_compare.py) and against each other.

## Excluded cases and non-claims

Excluded from `head_screen::ties_flat_rows_and_wide_margins_take_the_exact_order`:

- `Case { pairs: true, ..Case::new(16_384, 512, 3, 512, 0.5, 7) }`
- `Case::new(65_536, 512, 3, 300, 10.0, 9)`
- `Case { min_rank: 0, ..Case::new(16_384, 512, 3, 512, 0.5, 10) }`
- `Case { min_rank: 100, ..Case::new(16_384, 512, 3, 512, 0.5, 11) }`
- `Case { full: true, ..Case::new(8192, 512, 3, 512, 1.0, 12) }`
- `Case { full: true, ..Case::new(8192, 1024, 7, 512, 1.0, 13) }`

Also excluded:

- `head_screen.rs::full_head()` (`SPK_HEAD_FULL` / K03 `k03_linear.cu` bit-for-bit comparison) and
  `sparkplug-format`'s `int4::quantize` + `build_q2` weight generator (this fixture uses
  deterministic synthetic Q2/INT4 tensors of exact `(16384, 512)` and `(512, 512)` shapes; the
  independent Python oracle verifies `k_rescore_u4` bit-exactness and `rel <= 2e-3` against
  `reference::k13::row_dot`).
- `k_head_screen_rows` (`rows > 4`), `k_rescore_mma`, multi-entry `entry_rows`, `SPK_HEAD_ARGMAX`,
  `a_nan_activation_row_is_a_numeric_fault`, `CudaBackend`, physical GPU hardware parity, timing,
  performance, and production CUDA coverage credit (`0/190`).

## Modeled operations and compile-time lowerings

Operations modeled locally in [head_zero_ties.cpp](head_zero_ties.cpp) because they are absent from
standalone emulator API 1 (`c4049977a84a662cffed56fd6526626bb46c13d5`):

1. **`__shfl_sync(0xFFFFFFFFu, v, src_lane)`**: indexed warp shuffle built on internal
   `emu::warp_op` / `emu::Lane` (not API 1); enforces full mask, whole-warp convergence, and
   `src_lane < 32`.
2. **`__fsub_rn(float a, float b)`**: `emu::add_rn(a, sign_flip(b))` local to this fixture; does not
   edit `emu/` or duplicate the standalone `fsub` track.
3. **`atomicAdd`, `atomicOr`, `atomicAnd` (`uint32_t*`)**: cooperative single-host-thread RMW
   helpers (fibers yield only at barriers and warp ops; no cross-SM hardware memory-ordering model).
4. **`short2`, `make_short2`, `make_uint4`**: POD vector types/constructors missing from
   `emu/include/cuda_runtime.h`.
5. **`#define SPK_L2HINT_K13 0`**: disables `spk_l2hint.cuh` inline PTX L2 hints so weight loads
   route through `__ldg` and are bounds-checked by `emu::weights` over the contiguous read-only
   `[head | q2_codes | q2_params]` arena.
6. **`rt->screen_scratch` allocation**: `adapters/sparkplug/runtime.cpp` leaves `screen_scratch`
   NULL; allocated here with 512-byte pre/post guards.
7. **Ephemeral chevron lowering (2 lines)**: after SHA-256 verification, `head_zero_ties.py` writes
   an ephemeral temp copy of `head_rescore.cuh` with `k_rescore_u4<<<...>>>` and
   `k_rescore_mma<<<...>>>` lowered to `spk_launch(...)`.
8. **Static `__shared__` emulator limit**: static `__shared__` arrays (`wmax`, `mx`, `s`, `red`,
   `s_fill`, `pd`, `fe`, `il`, `sc`, `part`) map to `thread_local` storage via `cuda_runtime.h`;
   unlike `extern __shared__ float xs[]` (`emu::shared_region`), they are neither re-poisoned
   between launches nor bounds-checked by the emulator.

## Pre-execution predictions

- **Green (unmodified kernel)**: `emu::require_build()` passes, 8/8 malformed-argument refusals
  pass with zero bytes modified, all 512-byte pre/post guards and untouched tails remain exact on
  both `0xEE` and `0x11` runs, and all 8 logical output buffers match the frozen independent Python
  oracle SHA-256 digests (`MATCH`).
- **Red (`--falsify`, 13 memory-safe faults)**:

| Fault | Target | Predicted first diff `(case, field, index, guard_mask)` | What it proves |
| --- | --- | --- | --- |
| `tie_boundary_drop_511` | `k13_screen.cu` | `(0, "cand_ids", 511, 0)` | Exact rank 511/512 tie-boundary misselection (`512` enters slot `511`) |
| `tie_boundary_id_shift` | `k13_screen.cu` | `(0, "cand_ids", 0, 0)` | Drops ID `0`, shifts tie selection to `[1..512]` |
| `neg_zero_tie_misselection` | `k13_screen.cu` | `(0, "cand_ids", 3, 0)` | Splitting `-0.0` below `+0.0` displaces low `-0.0` IDs (`3, 7, 15, 255, 511`) |
| `tie_boundary_reverse_chunk` | `k13_screen.cu` | `(0, "cand_ids", 0, 0)` | Reverse chunk scan selects `[512..1023]` on Row 0 and wrong ties on Row 1 |
| `stale_overflow_flag_not_cleared` | `k13_screen.cu` | `(1, "ctl", 332, 0)` | Flag-clear control: undetected on Case 0, caught on Case 1 `flags_out` |
| `overflow_flag_omitted` | `k13_screen.cu` | `(0, "ctl", 332, 0)` | Missing `SPK_CTL_SCREEN_OVERFLOW` on Case 0 |
| `overflow_at_exact_cap` | `k13_screen.cu` | `(1, "ctl", 332, 0)` | False overflow when `n_s == cap` (`512 == 512`) on Case 1 |
| `cand_count_short_by_one` | `k13_screen.cu` | `(0, "cand_logits", 511, 0)` | Short `cand_count` leaves slot 511 unscored and corrupts `ctl.cand_count[0]` |
| `collect_quarter_skips_slow_path` | `k13_screen.cu` | `(0, "cand_ids", 1, 0)` | Dropping candidates so `total == kTMax` bypasses slow path (`[0, 4, 8, ...]`) |
| `untouched_tail_overwrite` | `k13_screen.cu` | `(1, "tail_cand_ids", 528, 0)` | Writing past `cand_count[1] = 16` corrupts untouched tail slot 16 |
| `guard_overrun_cand_ids_post` | `k13_screen.cu` | `(0, "guard", 0, 8)` | Detects 4-byte post-canary overrun behind `cand_ids` (`GUARD_IDS_POST`) |
| `guard_overrun_ctl_post` | `k13_screen.cu` | `(0, "guard", 0, 128)` | Detects 4-byte post-canary overrun behind `ctl` (`GUARD_CTL_POST`) |
| `rescore_wrong_candidate_id` | `head_rescore.cuh` | `(0, "cand_logits", 512, 0)` | Swapping `id ^ 1` in `k_rescore_u4` alters Case 0 Row 1 exact logits |

## Frozen independent oracle digests

- `inputs` (7,709,796 B): `5afb414bbdff420ba5232dac18d64b072846fd4340ab878819b79f1722ac62bc`
- `case0_approx` (131,072 B): `591c757c447c95ada12f4be05b5040a3c506adf25686ed121d4f65489461e687`
- `case0_cand_ids` (4,096 B): `4c2104bd3ee73c6720e9278d2174a15c3a293754b66584d45c5c79366819a02f`
- `case0_cand_logits` (4,096 B): `b9dbc095cfda856f37222d4cc34d6c1bd2f7f9612fdbad1fea02d49d73c0a360`
- `case0_ctl` (512 B): `5ab15d4af920f1fb3b556fa76e1056020e30cfc1e316b2b932adfff4530c9970`
- `case1_approx` (4,096 B): `4815e5aa954dc859dd8ab2085cd4a05fd71e0a4fd64f5c8a6e2b90f25012e32c`
- `case1_cand_ids` (2,112 B): `69f0d4e5b4a3fe418033ece59779271232dc240a96a7ad11160abbfdbe456501`
- `case1_cand_logits` (2,112 B): `0b95cd70b101c4e3cd205533ebba95343727618169c5fd60cce88e3b13505cab`
- `case1_ctl` (512 B): `a194d77b3e8029036c4e0b4fd7d5e47a4815562e2adfb152904b6c0225561f3a`

## Run (CPU only)

Linux with GNU C++17 and Python 3.8+, from the root of this repository with `SPARKPLUG_ROOT` set to
a clean Sparkplug checkout at `eff3b1e192c37b7dc3b488ab34ab483c58a8927a`:

```sh
git -C "$SPARKPLUG_ROOT" diff --quiet eff3b1e192c37b7dc3b488ab34ab483c58a8927a &&
  python3 -B tests/head_zero_ties/head_zero_ties.py "$SPARKPLUG_ROOT" --falsify
```

Offline oracle/pin self-check (no compiler invoked):

```sh
python3 -B tests/head_zero_ties/head_zero_ties.py --check-oracle "$SPARKPLUG_ROOT"
```
