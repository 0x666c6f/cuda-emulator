# S2 install decision after count readback

From the emulator root, use a read-only Sparkplug checkout at
`eff3b1e192c37b7dc3b488ab34ab483c58a8927a` and a new output directory.
This manual Linux CPU test requires Python 3.8+, Git and GNU C++17.

```sh
timeout 90s nice -n 15 python3 -B tests/s2_install_gate/check.py "$SPARKPLUG_ROOT" "$TMPDIR/probe-out"
```

The driver checks five source digests and compiles lines 615–623 of
`crates/sparkplug-cuda/kernels/k08_s2.cu` directly after injecting four counters.
The contract comes from `include/sparkplug_s2.h` and
`tests/packed_scales.rs::experts_with_too_many_far_rows_stay_as_they_were`
in that crate. The real limit is from `kernels/k08_s2.cuh`.

All cases require success and compare all six statistics, the full 64-byte
guarded weight buffer and the 15-byte image. A maximum of 1,675 or seven
changed exponents vetoes installation. At 1,674 and 1,673 the recorder requires
one pitched copy followed by one sync. With installation off, a usable result
leaves every byte untouched and makes neither call. The control changes only
`>` to `>=`. At equality it must report unusable, skip both calls and leave
the weights intact. Every other case must retain its original result.

Output files remain in the new directory. A mismatch or build failure exits
nonzero. This checks only the host decision with miniature copy dimensions.
It does not run Rust, compute the counters, pack scales, test real CUDA calls
or establish device parity.
