# L1 draft-head screen host validation (`m2_l1::malformed_calls_are_rejected`)

[check.py](check.py) compiles and executes the real source-pinned host validation
prefix of `spk_m2_draft_head_screen` (`crates/sparkplug-cuda/kernels/l1_draft_screen.cu`,
lines 526–554, plus `kRows` from `head_rescore.cuh`, line 17) on CPU through the
standalone emulator runtime shim (`emu/api.cpp`, `emu/cuda_emu.cpp`,
`adapters/sparkplug/runtime.cpp`) for the sole target test ID
`m2_l1::malformed_calls_are_rejected`.

It is a self-contained manual check under `tests/l1_validation/`: CMake, CTest,
the emulator core, and the Sparkplug adapter are unchanged.

## Pinned external inputs

The Sparkplug sources are not copied into this repository. Pass a read-only
Sparkplug checkout at commit `eff3b1e192c37b7dc3b488ab34ab483c58a8927a`
(tree `87f1518fa411f0170a2ec5d301c56be7af2359c8`):

| Sparkplug path | Git blob SHA-1 | SHA-256 |
| --- | --- | --- |
| `crates/sparkplug-cuda/tests/m2_l1.rs` | `efa3eae9e59397609e638309af8bad26f8df6335` | `43a75d3672aba0ffbeea359b14089cfd6b316f344e17dbebf4bd40eef2dcb67e` |
| `crates/sparkplug-cuda/kernels/l1_draft_screen.cu` | `a82362cca8cb98c35ea1010a0124002f45c0a33b` | `971afb018c5bc2c5c02a2b7d47e072c4a074c33b17f4ea9d3e6f2dcbd7f2e474` |
| `crates/sparkplug-cuda/kernels/head_rescore.cuh` | `88f74e854349e9b4788f7865f378aa987c913158` | `c7734fb571a7f860e1984fc52021c4c5bd82007042eb685a48cb142ed877dd95` |
| `crates/sparkplug-cuda/include/sparkplug_m2.h` | `4d19232d17fe61fc1ffb8d0df14222875ec7f711` | `8c915a54c484ee54d3d300a554426ccceb38d25b698c5c1a05e677eaa18e1f37` |
| `crates/sparkplug-cuda/include/sparkplug_cuda.h` | `53dc3b5d568a7fd207349b98ce138fe1fef57589` | `ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e` |
| `crates/sparkplug-cuda/kernels/common.cuh` | `2c79fd93b7a66a3aaa7be7acba1f725ba1280df0` | `22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0` |
| `crates/sparkplug-cuda/shim/rt_internal.h` | `d36ad93ab79e1cc88b83ddbee270dc4be5f8d1f0` | `1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02` |
| `crates/sparkplug-cuda/src/device.rs` | `8227ecd9b9fc67d6976c9759db02329796a08bfb` | `3e077bb5b5493c93eb20214e40c689fb3efd847bc77ee0b5f87ac521cd67be54` |
| `crates/sparkplug-cuda/src/step_graph/ffi.rs` | `964ffbf9f5713428e036dd3153f76cf72957aca1` | `525a61f0e064459685d6ac7f1ccd5615e0dd6d7a0ae54a1d495684469c2958fe` |

`check.py` also verifies all 16 files in
[adapters/sparkplug/source.sha256](../../adapters/sparkplug/source.sha256) and
cross-checks the exact `malformed_calls_are_rejected` body in `m2_l1.rs`, the
`SpkStatus -> BackendError` mapping in `device.rs`, and the
`M2Call::DraftHeadScreen` dispatch in `ffi.rs`.

## Isolation boundary

`check.py` slices `l1_draft_screen.cu` verbatim from `aligned(...)` (line 526)
through the final alignment guard returning `SPK_E_UNSUPPORTED` (line 554),
asserts that the immediately following non-blank line is `ScreenP sp = {};`
(line 556, where compute setup begins), asserts no launch tokens appear in the
slice, and replaces everything from `ScreenP sp = {};` onward with a call to
`l1_validation_compute_marker(...)`. That marker increments a call counter,
records derived geometry (`v, d, rows, cap, tiles, groups32, groups64, stride,
codes_bytes, params_bytes, entry_rows`), performs zero kernel launches and zero
buffer writes, and returns `SPK_OK`.

## Run

Linux, GNU C++17 (`g++`) and Python 3.8+. From the repository root:

```sh
timeout --kill-after=3s 90s nice -n 15 python3 -IB tests/l1_validation/check.py "$SPARKPLUG_ROOT"
```

All temporary generated headers, objects, and executables live in a temporary
directory under `TMPDIR` that is deleted on exit.

## Checked vectors and weakened control

Each run invokes `spk_m2_draft_head_screen` 21 times sequentially on one
`SpkRt*` with 10 guarded host buffers (`head`, `q2_codes`, `q2_params`,
`shortlist`, `x`, `approx`, `cand_ids`, `cand_logits`, `argmax_out`, `ctl`,
each carrying 512-byte pre/post canaries) under two pre-call fills (`0xEE` and
`0x11`):

- **Valid endpoints (indices 0 and 20):** `Case::new(64, 64, 1, 8, 2.0, 22)` ->
  `SPK_OK` (`0`), `marker_delta = 1` (cumulative `marker_total = 2`), empty
  `rt->err`, `0` launches, `0` payload/guard writes, `0` arg mutations, exact
  derived geometry `[64, 64, 1, 8, 4, 2, 1, 640, 1024, 256, 1]`.
- **18 malformed vectors (indices 1–18):** exact `m2_l1.rs` list ->
  `SPK_E_INVALID` (`4`), `marker_delta = 0`, exact `rt->err` diagnostic, `0`
  launches, `0` payload/guard writes, `0` arg mutations.
- **Misaligned activations (index 19, `x + 2`):** `SPK_E_UNSUPPORTED` (`2`),
  `marker_delta = 0`, exact alignment diagnostic, `0` launches, `0`
  payload/guard writes, `0` arg mutations.
- **Weakened guard control (`drop_x_align_guard`):** removes `!aligned(a->x, 4) || `
  once from the extracted prefix. Predicted and verified RED against baseline at
  index 19 (`x_misaligned_plus2`: `SPK_E_UNSUPPORTED (2) -> SPK_OK (0)`,
  `marker_delta: 0 -> 1`, cumulative `marker_total: 2 -> 3`, all 18 `Invalid`
  vectors and both valid endpoints unchanged).

Independently frozen canonical JSONL SHA-256 digests:

- Baseline (4,889 bytes): `d722ee923335f3cdd72556cf526a75be6ac694b902444438937c3eaa95f74a6b`
- Weakened control (4,833 bytes): `eec97a9f6007500d875656641926e0f02ee86065414d5539ed3745fdcaf6cfbe`

## Skipped layers and limitations

This fixture checks only the C++ host validation prefix of
`spk_m2_draft_head_screen` for the 21 calls of
`m2_l1::malformed_calls_are_rejected`. The following layers are **skipped**:

1. **Rust `CudaBackend` / FFI wrapper (`src/device.rs`, `src/step_graph/ffi.rs`):**
   `Device::launch_m2`, `Device::check`, `Device::sync`, `Device::alloc`,
   `Device::write`, `captured_call`, and `M2Call::DraftHeadScreen` FFI
   marshaling are source-pinned and textually cross-checked only; no Rust code
   is compiled or executed.
2. **CUDA runtime shim (`shim/rt.cpp`):** `spk_rt_create`, `spk_rt_alloc`,
   `spk_rt_copy`, `spk_rt_sync`, `cudaStreamSynchronize`, and `spk_rt_last_error`
   are replaced by the hosttest stub `adapters/sparkplug/runtime.cpp` (`emu::runtime(1)`
   and `spk_fail`).
3. **Quantization and Q2 builders (`int4::quantize`, `int4::pack`, `build_q2`):**
   Host buffers hold uniform fill bytes (`0xEE`/`0x11`, plus `SpkStepCtl.cand_count = [7; 8]`),
   which the validation prefix never dereferences.
4. **Compute stages and CUDA launches (`l1_draft_screen.cu` line 556 onward):**
   `cudaFuncSetAttribute`, `k_q2_screen`, `k_q2_select`, `launch_rescore`
   (`k_rescore_u4` / `k_rescore_mma`), `k_pick` / `k_pick_draw`, and
   `spk_launched` are replaced by the counted compute-boundary marker. Valid
   endpoints therefore prove only that host validation accepts `ok` before and
   after 19 rejected calls on the same `SpkRt*`, not that GPU kernels execute,
   produce valid logits/picks, or keep a real CUDA stream healthy across
   `dev.sync()`.
5. **Unexercised validation branches and sibling `m2_l1.rs` tests:**
   Branches not hit by `malformed_calls_are_rejected` (e.g. null `rt`/`a`,
   `entry_rows != 0`, `draft_index != 0`, `v == 0`/`> 65536`, `d == 0`/`> 4096`,
   null/short `head`/`q2_params`/`x`/`cand_logits`/`argmax_out`, other buffer
   misalignments) and all other tests in `m2_l1.rs` (ties, margins, graph
   replay, `SPK_HEAD_DRAW`, shadow checks, 44,800×3,072 shape) are excluded.
6. **Hardware, CI, and coverage credit:**
   No GPU execution, device memory-ordering check, timing/performance claim,
   CI run, independent review, or production CUDA coverage credit (`0/190`
   unchanged).
