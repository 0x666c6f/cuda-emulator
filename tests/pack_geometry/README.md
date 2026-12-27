# Expert packing eligibility

Run this manual CPU check from the emulator root with Git, Python 3.8+, Rust
2021 and a host linker. Set `SPARKPLUG_ROOT` to a read-only Sparkplug checkout
at `eff3b1e192c37b7dc3b488ab34ab483c58a8927a`.

```sh
timeout 50s nice -n 15 python3 -IB tests/pack_geometry/check.py "$SPARKPLUG_ROOT"
```

The driver verifies the source commit, tree, two blob IDs and file digests.
It uses the dimensions, plane size and two invalid weights from
`crates/sparkplug-cuda/tests/packed_scales.rs` lines 19–20, 24 and 267
for `packed_scales::only_experts_of_the_kernels_geometry_are_packed`.
It compiles the original `s2_pack` method from `src/device.rs` lines 515–524
in that crate with a local recorder at the runtime boundary.

With installation enabled, W25Q2 at 4096 × 768 and MXFP4 at 64 × 64,
64 × 768 and 4096 × 64 must return `None` with zero calls. MXFP4 at
4096 × 768 must pass the original weight, image and install flag exactly
once and return the recorder's marker. Every case checks that the weight,
the aliased 98,304-byte scratch plane and both 64-byte guards stay unchanged.

## Predicted extra calls from weakened guards

| Guard change | Additional admitted inputs |
| --- | --- |
| Ignore format | W25Q2 at 4096 × 768 |
| Ignore n | MXFP4 at 64 × 768 |
| Ignore k | MXFP4 at 4096 × 64 |
| Accept either matching dimension | MXFP4 at 64 × 768 and 4096 × 64 |

One executable checks all five outcomes for the original and each modified
copy. The recorder uses distinct symbolic format tags, only the relevant
weight fields and a synthetic success result. It never dereferences device
addresses. This fixture checks the Rust decision and call arguments only.
It provides no ABI, kernel, packed output, device or performance evidence.
