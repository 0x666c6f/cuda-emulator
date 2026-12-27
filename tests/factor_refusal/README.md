# K09 factor-commit host validation and refusal boundaries

This manual CPU check covers the host validation prefix exercised by the first
loop of `gdp_factor::unsupported_calls_and_rings_the_step_does_not_fit`. From
the emulator root on 64-bit Linux with Python 3, Git, GNU C++17, GNU `ar` and
Rust (edition 2021), run

```sh
python3 -IB tests/factor_refusal/check.py "$SPARKPLUG_ROOT"
```

The argument is a local Git repository containing Sparkplug commit
`eff3b1e192c37b7dc3b488ab34ab483c58a8927a`. The runner reads Git blobs without
modifying either repository, verifies every blob SHA-1 and SHA-256, and compiles
in a temporary directory. It needs no Cargo dependencies, CUDA toolkit or model.

## What runs

- `crates/sparkplug-cuda/tests/gdp_factor.rs` (`be52b2cdf0b6d63aee21ba9b5282ef73c2f2ba5d`,
  lines 18–23, 97–116 and 312–316) supplies the Nano mixer geometry, base
  `SpkGdpDecodeArgs` with `SPK_GDP_FACTOR_COMMIT`, and the four refusal inputs
  (`small`, `rows: 9`, `rows: 0`, `ctl: 0`).
- `crates/sparkplug-cuda/src/device.rs` (`8227ecd9b9fc67d6976c9759db02329796a08bfb`,
  lines 20–29 and 135–148) and `crates/sparkplug-core/src/{backend,geometry,error}.rs`
  provide `SpkGdpDecodeArgs`, `GdpGeom`, `entry_count`, `status` and `Device::check`
  mapping `SPK_E_UNSUPPORTED` (2) and `SPK_E_INVALID` (4) to `BackendError::Unsupported`
  and `BackendError::Invalid`.
- `crates/sparkplug-cuda/kernels/k09_gdp.cuh` (`410ab80770f44d2c351c0dc2cea232f9e29c0f01`,
  lines 13–15 and 84) and `crates/sparkplug-cuda/kernels/k09_decode.cu`
  (`da8062482b687ba0ce302e93d4825184e9cd8b56`, lines 32–78 and 351–458) provide
  `factor_floats` and the unmodified `spk_k_gdp_decode` host function up to a
  recorder stub for `launch_step<TPR, R>`, linked with `spk_fail` from
  `adapters/sparkplug/runtime.cpp`.

The fixture constructs the factor flag and a minimal Rust caller. It calls
`entry_count`, the C entry point and `Device::check` directly. It skips
full device dispatch and capture. Launch counts below are recorder calls.

| Case | Launch count | Expected outcome |
| --- | ---: | --- |
| `small` (`1×8×8`, `nh=4`, `65 > 64`) | 0 | `Unsupported`: factor record (65 floats) > state (64 floats) |
| `rows_9` (`rows=9 > kMaxRows=8`) | 0 | `Unsupported`: 9 rows per entry; window at most 8 |
| `rows_0` (`rows=0`) | 0 | `Invalid`: empty geometry |
| `null_ctl` (`ctl=0`) | 0 | `Invalid`: null buffer |
| `nano_1` (`24×128×64`, `nh=3`, `rows=1`, `577 <= 8192`) | 1 | `Ok(())`, `<16, 1>`, 1024 threads, 65,424 B smem |
| `rows_8` (`rows=8 == kMaxRows`) | 1 | `Ok(())`, `<0, 0>`, 1024 threads, 96,000 B smem |
| `small_nh3` (`1×8×8`, `nh=3`, `49 <= 64`) | 1 | `Ok(())`, `<0, 0>`, 32 threads, 37,456 B smem |
| `small_no_factor` (`1×8×8`, `nh=4`, `flags=0`) | 1 | `Ok(())`, `<0, 0>`, 32 threads, 43,520 B smem |
| `tight_111_vs_112` (`1×8×14`, `nh=5`, `111 <= 112`) | 1 | `Ok(())`, `<0, 0>`, 32 threads, 54,800 B smem |
| `small_nh5` (`1×8×8`, `nh=5`, `81 > 64`) | 0 | `Unsupported`: factor record (81 floats) > state (64 floats) |
| `null_records`, `bad_dim`, `unaligned_ring`, `over_smem` | 0 each | Exact `Invalid` or `Unsupported` diagnostic |
| `rust_partial_entries`, `ffi_null_rt`, `ffi_null_args`, `ffi_partial_entries` | 0 each | Exact `Invalid` refusal before launch |

Because reachable geometries enforce `dk % 8 == 0` and `dv % 2 == 0`, `dv * dk`
is even while `factor_floats(nh, dk, dv) = nh * (dk + dv) + 1` is odd; `111 <= 112`
is the tightest valid gap (`dv * dk - 1`) and `65 > 64` is the tightest overflow
(`dv * dk + 1`). A predeclared wrong-guard mutant weakens the capacity bound in
`k09_decode.cu` from `(uint64_t)p.dv * p.dk` to `(uint64_t)p.dv * p.dk + 1u`
(omitting the scalar decay slot `e`). Only `small` (`65 vs 64`) may change,
falsely launching once; every other case must match the unmodified guard.

## Scope limits

The ten original buffer addresses point to 128-byte-aligned host guard blocks that must
stay byte-for-byte unchanged. This check covers host validation and error
classification only. It does not run `k_gdp_step`, device-memory ring capacity
checks (`ring_entries`, `commit_row`, `NUMERIC_FAULT`), mixer arithmetic, the
reference backend or a GPU, and establishes no device parity or coverage credit.
