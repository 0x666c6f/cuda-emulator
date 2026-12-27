# M2 step-graph begin/end record fixture

[m2_glue_records.py](m2_glue_records.py) compiles and runs Sparkplug's M2 step-graph glue kernels
(`spk_sg_begin` and `spk_sg_end` in `crates/sparkplug-cuda/kernels/step_graph_ffi.cu`) on the
standalone CPU functional emulator across the exact 27-case × 6-step eager matrix of
`m2_glue::begin_and_end_on_the_device_write_what_the_cpu_definition_writes`.

It is a self-contained manual fixture under `tests/m2_glue_records/`: CMake, CTest, the emulator
core, the Sparkplug adapter, and `tests/frozen_byte_compare.py` are unchanged.

## Input from outside

The Sparkplug kernel and headers are not copied into this repository. Pass the root of a pinned
Sparkplug checkout as `SPARKPLUG_ROOT`:

| What | Pin |
| --- | --- |
| Sparkplug commit | `eff3b1e192c37b7dc3b488ab34ab483c58a8927a` |
| `crates/sparkplug-cuda/kernels/step_graph_ffi.cu` (SHA-256) | `dc9de6901417dd44092c774c5e7f6ef1480b9a307823a0992e51408c1f5f0a2d` |
| `crates/sparkplug-cuda/include/sparkplug_m2.h` (SHA-256) | `8c915a54c484ee54d3d300a554426ccceb38d25b698c5c1a05e677eaa18e1f37` |
| `crates/sparkplug-cuda/tests/m2_glue.rs` (SHA-256) | `5570e92b43e666819b5cbc90926c9b52920606cfe48e03c9a282660ac1b88353` |

The runner checks all 10 pinned Sparkplug files in `SOURCES` plus
[adapters/sparkplug/source.sha256](../../adapters/sparkplug/source.sha256) before building, and
never modifies `$SPARKPLUG_ROOT`.

### Explicit compile-time lowering on the ephemeral copy

`step_graph_ffi.cu` uses CUDA triple-chevron launch syntax on two lines (`k_sg_begin<<<...>>>` and
`k_sg_end<<<...>>>`) and the CUDA alignment macro `__align__(8)` on two `__shared__` arrays:

- After verifying the unmodified `step_graph_ffi.cu` SHA-256, `m2_glue_records.py` writes an
  ephemeral build copy in its temporary directory with ONLY those two chevron launch lines lowered
  to `spk_launch(rt, k_sg_begin, dim3(1), dim3(32u * a->entries), 0, *a);` and
  `spk_launch(rt, k_sg_end, dim3(1), dim3(32u * a->entries), 0, *a);` (failing closed if either
  exact line does not occur once).
- `m2_glue_records.cpp` defines `__align__(n)` as `__attribute__((aligned(n)))` before including
  the ephemeral copy.

All kernel bodies (`batch_window`, `k_sg_begin`, `record_word`, `k_sg_end`), argument checks
(`check`, `spk_sg_begin`, `spk_sg_end`), and `spk_m2_abi_table` compile verbatim.

## Prerequisites and run commands

Linux, GNU C++ (`g++`) with C++17, and Python 3.8+. From the root of this repository, with
`SPARKPLUG_ROOT` set to a clean checkout at `eff3b1e192c37b7dc3b488ab34ab483c58a8927a`:

```sh
git -C "$SPARKPLUG_ROOT" diff --quiet eff3b1e192c37b7dc3b488ab34ab483c58a8927a &&
  python3 -B tests/m2_glue_records/m2_glue_records.py "$SPARKPLUG_ROOT" --falsify
```

Without `--falsify`, only the lowered unmodified kernel runs. With `--falsify`, 12 mutated copies
are compiled and executed in an ephemeral temporary directory deleted on exit.

To verify the independent pure-Python oracle against its frozen literal digests without compiling:

```sh
python3 -B tests/m2_glue_records/m2_glue_records.py --check-oracle
```

## What is compared

- **ABI and refusal checks**: `emu::require_build()`, all 25 entries of `spk_m2_abi_table`, and 17
  malformed-argument refusals (`SPK_E_INVALID` with unchanged guarded buffers).
- **27-case × 6-step eager matrix**: all 15 `GraphKey` shapes (`B ∈ {1, 2, 4, 8, 16}`,
  `k ∈ {0, 1, 2}`, `verify ∈ {0, 1, 2}`) and batch sizes `n ∈ [1..16]`:
  - **126 `spk_sg_begin` calls** + **180 `spk_sg_end` calls** = **306 ordered per-call frames**.
  - **738 published `SpkSgRecord`s** (`94,464` bytes), including **4 ring-wrap cases** over the
    64-record staging ring (`B=8 n=11 -> 66`, `B=8 n=16 -> 96`, `B=16 n=11 -> 66`, `B=16 n=16 -> 96`)
    plus 27 end-of-case ring snapshots.
  - **Dual-fill runs (`0xEE` and `0x11`)** compared via [frozen_byte_compare.py](../frozen_byte_compare.py)
    against frozen SHA-256 literals for the full 2,754,790-byte stream, all 27 per-case streams and
    record sequences, and the 4 aggregate digests (`all_records`, `all_work_ctls`,
    `all_used_batch_ctls`, `all_entry_slots`).
  - **Pointer tags and guards**: `SpkStepCtl.batch` is tagged (`0` = null, `1` = `&batch_view`,
    `2` = other) before zeroing for ASLR-independent comparison. All 6 allocations carry 512-byte
    pre/post canary guard bands verified alongside unused tails and read-only buffers after every
    single call.

## Injected faults (`--falsify`)

| Fault | Category | Predicted first catch `(call, case, kind, guard_mask)` |
| --- | --- | --- |
| `shifted_record_active_routes` | Shifted `SpkSgRecord` field (`120 -> 124`) | `(0, 0, end, 0x00)` |
| `shifted_ctl_batch_index` | Shifted `SpkStepCtl` field (`196 -> 208`) | `(30, 4, begin, 0x00)` |
| `omitted_begin_batch_ptr` | Omitted `c->batch = bv` write in `k_sg_begin` | `(18, 3, begin, 0x00)` |
| `omitted_end_write_work_ctl` | Missing `work_ctls` write-back in `k_sg_end` | `(0, 0, end, 0x00)` |
| `omitted_end_write_batch_ctl` | Missing `bv->ctls` scatter in `k_sg_end` | `(19, 3, end, 0x00)` |
| `omitted_end_write_batch_flags` | Missing `bv->flags` window advance in `k_sg_end` | `(175, 19, end, 0x00)` |
| `omitted_end_write_staging_seq` | Missing `sv->write_seq` update (ring written) | `(0, 0, end, 0x20)` |
| `omitted_end_write_publish` | Missing ring record and `sv->write_seq` publish | `(0, 0, end, 0x00)` |
| `ring_wrap_off_by_one` | Ring wrap modulo `records - 1` instead of `records` | `(221, 20, end, 0x00)` |
| `oob_padding_scatter` | Padding entry `b >= live` scatters into `bv->ctls` | `(19, 3, end, 0x04)` |
| `guard_overrun_work_pre_canary` | 4-byte write into `work_ctls` pre-canary guard | `(18, 3, begin, 0x01)` |
| `guard_overrun_ring_post_canary` | 4-byte write into staging ring post-canary guard | `(0, 0, end, 0x20)` |

## What a pass does not show

- Not that `a_captured_glue_pair_replays_like_the_cpu_definition` or CUDA graph capture/replay
  passes.
- Nothing about `CudaBackend`, physical GPU hardware parity, device memory ordering, timing,
  performance, or Sparkplug production CUDA coverage credit.
