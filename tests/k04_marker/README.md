# K04 nonfinite output channels

Manual, synthetic CPU diagnostic for `prefill::non_finite_values_stay_where_the_reference_puts_them`
(Sparkplug `daa208b9142bcdd594e85aae89a371ba24d63e94`, tests/prefill.rs:241). From the
emulator root with GNU C++17 and Python 3.9+ on Linux, first print the frozen case and
expected-output hashes, then run the check.

```sh
python3 -IB tests/k04_marker/check.py SPARKPLUG_ROOT --freeze
python3 -IB tests/k04_marker/check.py SPARKPLUG_ROOT
```

The check calls `spk_k_linear_prefill` in the pinned, unchanged `k03_linear.cu` with
400 channels, K=352, 30 rows, all rows selected, aligned F32 output and no FP8 mode.
It adapts a private copy of the [slab probe](../k04_slabs/README.md) to select the
three formats and trace the BF16 marker at instruction entry. It reuses that probe's
PTX mapping, scratch rendezvous at the second lookahead load (lines 725 and 776)
and refusal of unrelated routes. These are assumptions of a CPU harness. No slab
cases run. The test checks both block orders, the direct 1 x 2 x 1 launch, every
returned output, guard bytes, unchanged inputs and rejection of Y shifted by four bytes.

Weights start at one. Row r contains 352 copies of (-1)^r times (r+1). Every finite
partial sum is a small exactly representable integer. The scalar answer is 352 times
that activation. Only one weight or scale changes, in channel 37 and then 38.

| Format | Marker | Expected result per run |
| --- | --- | --- |
| INT4 | Group 2 BF16 scale 0x7f80 | 30 infinities with the row signs |
| MXFP8 | Group 2 E8M0 scale 255 | 30 NaNs, sign and payload ignored |
| Raw BF16 | Weight 70, 0x7fc0 | Marker enters A0 low in thread 87 or 91, then the finite-only MMA aborts |
| Raw BF16 finite control | Weight 70, 2 instead of 1 | Exactly 30 sums use 353 instead of 352 |

For INT4 and MXFP8, scaling follows the finite matrix products. Removing a marker
restores 30 cells and moving it changes exactly 60 finite-mask positions. Raw BF16
feeds the NaN directly to `mma_exact`. The control checks the same address with
finite arithmetic. Its 60 changed **values** say nothing about a BF16 NaN output
mask. An abort supplies no output evidence, including about earlier writes.

A separate private fault flips bit 1 of the F32 output pair index at line 868.
It must move channel 37 to 39, changing exactly those two columns in both orders
(in BF16, using the finite control). No production files change. This does not run
the Rust backend or its noisy inputs, infer device accumulation order, test warp
memory ordering, or establish device parity or production coverage.
