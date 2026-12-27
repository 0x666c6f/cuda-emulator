# Batched router routes and entry counts

Manual CPU fixture for the row and entry indexing in
`batch::the_router_of_a_batch_gives_a_row_its_own_routes`. Run it from the repository root on
little-endian Linux with GNU C++17 and Python 3. No model data or Sparkplug checkout is needed.

```sh
timeout 90s nice -n 15 python3 -B tests/batch_router/check.py
```

The reference is Sparkplug `eff3b1e192c37b7dc3b488ab34ab483c58a8927a`, read only:

- `crates/sparkplug-cuda/tests/batch.rs`, blob `5adf6da07c8be50a05024360d5f6ef2de9812cda`, lines 255–318.
  It gives the 17 windows, the first source row of each and the comparison with the row alone.
- `crates/sparkplug-cuda/kernels/k05_router.cu`, blob `88d02e555c1ed42578d9af1630acd99ea5b510f9`,
  lines 210–228, 339–362 and 557. It gives the row index, output strides, count and block grid.

## Checks

Source row `r` of 32 keeps `r + 1` of 32 routes, so all counts differ. Its kept lanes start at lane `r`
and wrap. Every route word carries its row and lane, dropped routes are ID -1 and weight 0.
All 17 windows of the Rust list run: four with `entry_rows` 0 and 13 batches of 2 to 24 entries.
Each row also runs alone.

`active_routes` is the word at byte 376 of each 512-byte control block. All 32 blocks are compared
in full, also those of entries that the batch does not have. IDs and weights have one 128-byte row of
guard on both sides, control blocks one whole block. The emulator checks its shared-memory guard.

Entry totals, both faulty bytes and three SHA-256 digests of the expected records are constants in `check.py`.
They were set before `launch.cpp` was written. The checker then repeats the Rust comparison between
measured launches: every row against the row alone, every entry against the sum of its own rows.

The fault uses a row's place in its block of eight for its place in the batch. In the window of nine
rows with three per entry, local row 8 has 30 routes and moves from entry 2 to entry 0. IDs and weights
stay right, and only two bytes of the guarded record change:

| Record byte | Control block | Expected | Fault |
| --- | --- | --- | --- |
| 3704 | entry 0, byte 376 | 69 (`0x45`) | 99 (`0x63`) |
| 4728 | entry 2, byte 376 | 87 (`0x57`) | 57 (`0x39`) |

## Limits

The kernel is a test-local copy of the indexing, not the pinned translation unit. Routes are inputs. A ballot
and population count stand in for the `__shfl_sync` loop, and a plain addition for `atomicAdd`: the
emulator has neither, and its blocks do not overlap. Logits, scores, top-k, ties, pruning, weight
normalisation and Groups are not covered. The Rust test uses 10 routes a row. No GPU or Rust test runs,
and this gives no device or production parity.
