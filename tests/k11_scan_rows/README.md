# K11: a prefill's scan against a step's scan

Manual CPU check of `k_dsa_scan_rows`, the scan K11 uses for a prefill group of 32 rows or more. Sparkplug's unchanged
`k11_dsa.cu` runs through its own launcher, `spk_k_dsa_index`, once as a prefill and once as a step (`from_ctl`). Both must leave
the same bytes, and [check.py](check.py) says what those bytes have to be.

From the repository root, on Linux with GNU C++17 and Python 3.9 or later:

```sh
python3 -IB tests/k11_scan_rows/check.py --mutate --nan SPARKPLUG_GIT_REPOSITORY
```

It reads six files at Sparkplug commit `daa208b9142bcdd594e85aae89a371ba24d63e94`, checks their SHA-256 and changes none. It took
about a minute on one 20-core aarch64 host. `--sanitize` builds the probe, the core and the adapter with
UndefinedBehaviorSanitizer, not the oracle. Exit 0 means everything below is as described.

## What is compared

The inputs are transcribed from the Rust test `dsa::the_scan_of_a_prefill_pass_writes_the_scores_of_a_steps_scan` (top-k 512,
capacity 900, stride 1024, 4 heads of 128), with one change: **no key code is a NaN**. The Rust test itself is not run.

| Start | Rows | Group | Scans of the prefill |
| --- | --- | --- | --- |
| 500 | 32 | 32 | `k_dsa_scan_rows` |
| 505 | 61 | 64 | `k_dsa_scan_rows`, last tile not full |
| 480 | 200 | 64 | `k_dsa_scan_rows` three times, then the generic scan for the last 8 rows |
| 860 | 64 | 64 | `k_dsa_scan_rows`; the last rows are past the capacity |
| 0 | 100 | 64 | none, no row sees more than the top-k |

Each case runs with 20, 20, 3 and 1 SMs, four thread schedules and three block orders. Two things must
match, including the words no row writes:

- **Scores:** every word of the score scratch, captured after each group's selection.
- **Selections:** all of `sel`, read once when the call returns. A wrong selection that a later write corrects would not show.

With 20 SMs a block of `k_dsa_scan_rows` has at most one item, so only the runs with 3 and 1 SMs reuse its staged queries. That
does not hold for the other scans. Launch names, grids and shared sizes are compared too.

The oracle, [oracle.cpp](oracle.cpp), uses integers only: one rounding to nearest even for each fused step. 77 of its scores are
compared with a second calculation in rationals. There is no tolerance.

## Controls

- **15 copies of the source with one mistake each in `k_dsa_scan_rows`** must be found. The step scan must stay right.
- **Keys read past the capacity** must stop all four runs from start 860 with SIGSEGV, and no other run. The other 16 must
  complete and be right.
- **A mistake in code both scans share** must be found by the oracle. The two scans still agree, so the Rust test's comparison
  cannot see it.

A run that stops has no output. It counts as a stop, never as a mismatch. Exit, status, guards, launches and the size of the
output are checked before anything is compared.

## NaN key codes

The Rust test's own keys hold 12 NaN codes (0x7F or 0xFF) in 11 records. The emulator stops on them with `NaN in finite E4M3
pair`, in 8 of the 10 calls; the other two score nothing. `--nan` checks that. It then repeats every case with a rule local to
this test, which turns a NaN code into a fixed FP16 NaN. With each of 0x7FFF, 0x7E00, 0xFE00 and 0x7C01 every byte is right and a
record with a NaN scores +0.

That is a diagnostic. The emulator turns every FP16 NaN into the same FP32 NaN, so it cannot show a payload that a device
might lose when the kernel cuts FP32 to BF16.

## Limits

- Finite keys do not cover the Rust test, and the NaN rule is not a device result. No test ID is closed by this check.
- One geometry, one KV layer, a flat slot. No page table and no other top-k.
- Four schedules, not all. The faults show what these runs can find, not that no other fault exists.
- No GPU result, no speed, and no claim about a coverage ledger. Hosted CI does not run it.
