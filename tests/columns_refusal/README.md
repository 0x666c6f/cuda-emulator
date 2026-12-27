# W2 column refusal before dispatch

This manual CPU check covers the first two loops of
`columns::what_has_no_columns_is_refused`. From the emulator root on 64-bit Linux
with Python 3, GNU C++17, GNU `ar` and Rust (edition 2021), run

```sh
python3 -IB tests/columns_refusal/check.py "$SPARKPLUG_ROOT"
```

The argument is a local Git repository containing Sparkplug commit
`eff3b1e192c37b7dc3b488ab34ab483c58a8927a`. The runner reads Git objects,
checks each blob ID and builds in a temporary directory. It needs no checkout
changes, Cargo dependencies, CUDA toolkit or model.

## What runs

- The inputs come from `crates/sparkplug-cuda/tests/columns.rs`, lines 395–406,
  blob `c91a03b176410d664586b10390c896553d3a6982`. Each loop reports its
  cases to a separate table of expected results in `probe.rs`.
- The Rust method from `src/device.rs:528–537` uses the consumer's weight,
  stats and format definitions. The test backend preserves numeric errors.
- Each foreign call increments a counter and runs the host checks from
  `kernels/k08_columns.cu:772–778` with that file's geometry, the consumer's
  `SPK_REQUIRE` and the emulator adapter's `spk_fail`. Passing all checks
  returns a test-only success with untouched zero stats at the cutoff.

| Input | Calls to C++ | Expected outcome |
| --- | ---: | --- |
| W25Q2, Mxfp4S2, 64 × 64 | 0 each | Ok(None) |
| Already reordered | 1 | Invalid (4), requires row layout |
| Expert address + 64 | 1 | Invalid (4), line alignment |
| 1,671,167 image bytes | 1 | Invalid (4), no room |
| 1,671,168 bytes (control) | 1 | Reaches cutoff |
| 1,671,166 bytes (control) | 1 | Invalid (4), no room |

The checker compares the full diagnostic as well as result and call count.
A second compiled guard lowers the minimum from `kW2` to `kW2 - 1u`.
Only the 1,671,167-byte case must change, reaching the cutoff. Exit zero
requires this exact difference and all other predictions to hold.

The fixture supplies synthetic metadata for twelve experts and two aligned
address tokens. Neither token is dereferenced. It omits record generation,
reordering, the subsequent expert launch and its error, and all device work.
Passing the cutoff establishes no successful reorder or hardware parity.
