# K03 Batch-Selector Boundary and Refusal Check

[k03_batch_selector.py](k03_batch_selector.py) compiles Sparkplug's production `k03_batch.cu` batch
selector (`spk_linear_batch_takes`) and `k03_linear.cu` decode launcher (`spk_k_linear_decode`) on
the CPU functional emulator and checks every selector boundary, supported decode fallback, and
fail-closed batch refusal (`SPK_E_UNSUPPORTED`, status `2`). Like [k01_launches.md](k01_launches.md),
it is a manual consumer-source check: CMake, CTest, the core library, and `adapters/sparkplug/*` are
unchanged.

## Input from a Sparkplug Checkout

Pass the root of a clean Sparkplug checkout at commit `eff3b1e192c37b7dc3b488ab34ab483c58a8927a`.
The runner only reads that checkout; it runs `sha256sum --strict -c adapters/sparkplug/source.sha256`
and checks these fixture-pinned digests before compiling:

| Path | SHA-256 |
| --- | --- |
| `crates/sparkplug-cuda/kernels/k03_batch.cu` | `2f9f5f246f4ab7199482deaafdde73b78de466f807af6cd4b61f7ededa10ebf1` |
| `crates/sparkplug-cuda/kernels/k03_linear.cu` | `7e4b3d789f3a46974a450074d8395391819084ea055fbc9a60ef8f87f5bc5fe6` |
| `crates/sparkplug-cuda/kernels/k03_linear.cuh` | `b3883b421774d56895ffa6b07f4bae4e98afae70841450fc930a4cc00bf009ef` |
| `crates/sparkplug-cuda/kernels/common.cuh` | `22fdd146aa135dee962c2cdfe379cacf20c04d55fdba7059667ba1324fa003f0` |
| `crates/sparkplug-cuda/include/sparkplug_cuda.h` | `ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e` |
| `crates/sparkplug-cuda/shim/rt_internal.h` | `1bebef28480dd95813df0f0f900f471cf3b083b4939f3288a0be85ab7a514c02` |
| `crates/sparkplug-cuda/prototypes/hosttest/emu/k03_emu.cpp` | `d3934533c6449638d53244f70e5b135eb9eefd0c5c2aa57782170a68dee9a9a8` |
| `crates/sparkplug-cuda/prototypes/k03_small_m/k03_small_m.cu` | `776e1d05903fcf2e498806c0dcca5461dde00323c28c5cd5392b48970d55633f` |
| `crates/sparkplug-cuda/prototypes/k03_small_m/k03_small_m.h` | `b877c604cc3bcdd0397159f9fcf942da79c8876584bdc833751ca7eacb109163` |

## Paired ODR-Safe Stub Strategy

In Sparkplug's original `crates/sparkplug-cuda/prototypes/hosttest/emu/k03_emu.cpp:16-17`,
`spk_linear_batch_takes` was stubbed to `return false;`, causing multi-row decode calls that select
`spk_linear_batch` in production to fall through into chunked `k_linear_decode` launches.

[k03_batch_selector.h](k03_batch_selector.h) compiles production's `spk_linear_batch_takes` from
`k03_batch.cu` (renaming out the unmodelled `k_linear_u4_batch` and `k_linear_fp16_batch` launcher
body) and provides a weak `SpkStatus spk_linear_batch(SpkRt*, const SpkLinearArgs*, bool)` stub
returning `SPK_E_UNSUPPORTED` (`"the batch kernels are not here"`):

- Standalone multi-TU builds compile one selector object from `k03_batch_selector.h`; callers link
  against both `spk_linear_batch_takes` and the weak refusal stub without duplicating stubs in test
  files.
- When paired with `hosttest/emu/k03_emu.cpp` in a consumer build, deleting only line 16
  (`bool spk_linear_batch_takes(const SpkLinearArgs*) { return false; }`) lets `k03_emu.cpp`'s
  strong `spk_linear_batch` definition override the weak stub cleanly with zero duplicate-symbol ODR
  conflict (verified live in the runner's `paired_strong_stub` build).

## Run

```sh
git -C "$SPARKPLUG_ROOT" diff --quiet eff3b1e192c37b7dc3b488ab34ab483c58a8927a &&
  python3 -IB tests/k03_batch_selector.py "$SPARKPLUG_ROOT" build/k03-batch-selector
```

All standalone translation units compile with `-Wall -Wextra -Werror` and call `emu::require_build()`.

## What Is Checked and Limits

- **`SPK_FMT_MXFP8_T16`:** Complete `rows = 1..33` sweep at `[64, 512]` (`1..8` single-launch green
  matching an independent Python scalar model and single-row invariance, `9..32` refused with status
  `2`, zero launches, and all `0x11` output bytes intact, `33` five-launch fallback green); sub-9-row
  shared-memory overflow at `[64, 8192]` (`rows = 4, 5` green vs `row = 6` status `2`); exact
  `SPK_LINEAR_PARTS_BYTES` (`4,718,592` B) cap at `[49152, 32]` (`row = 24` status `2` vs `row = 25`
  four-launch green); all six epilogues, `SPK_ROWS_COMMIT`, and invalid-argument `SPK_E_INVALID`
  (`status = 4`) guards.
- **`SPK_FMT_INT4G32_T16`:** `u4` path at `[64, 1536]` (`rows = 1..4` false, `rows = 5..32` status
  `2` refusal, `row = 33` and `SPK_ROWS_COMMIT` false, `SPK_EPI_WHT64_HALF` forcing non-`u4`); wide-K
  `u4_rows_smem` threshold at `[64, 8704]` (`row = 2` false vs `rows = 3, 4` status `2` refusal); and
  non-`u4` `[64, 736]` live `k_linear_decode<W_INT4>` execution (`rows = 1..8, 33`) vs status `2`
  refusal (`rows = 9..32`).
- **`SPK_FMT_RAW_BF16`:** `[64, 256]` across `rows = 1, 4, 8, 9, 16, 24, 32, 33` never selects batch
  and matches an independent Python BF16 scalar model on `k_linear_decode_bf16`.
- **Fault controls:** Four source-level selector mutants (`return false`, naive `9..32` range,
  `rows > 31` cap, and `RAW_BF16` batch acceptance) plus two comparator self-tests.
- **Limits:** Batch tensor-core kernels (`k_linear_u4_batch`, `k_linear_fp16_batch`) and single-row
  `k_linear_u4` remain unmodelled on CPU; this check claims no Sparkplug test-suite or GPU parity
  coverage.
