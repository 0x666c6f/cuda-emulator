# Batched router routes and entry counts

CPU fixture for the row and entry indexing of a batched top-k router: a row must get its own routes,
and an entry of a batch the sum of its rows' counts. Run it from the repository root on
little-endian Linux with GNU C++17 and Python 3. No model data is needed.

```sh
timeout 90s nice -n 15 python3 -B tests/batch_router/check.py
```

## Checks

Source row `r` of 32 keeps `r + 1` of 32 routes, so all counts differ. Its kept lanes start at lane `r`
and wrap. Every route word carries its row and lane, dropped routes are ID -1 and weight 0.
All 17 windows of rows run: four with `entry_rows` 0 and 13 batches of 2 to 24 entries.
Each row also runs alone.

`active_routes` is the word at byte 376 of each 512-byte control block. All 32 blocks are compared
in full, also those of entries that the batch does not have. IDs and weights have one 128-byte row of
guard on both sides, control blocks one whole block. The emulator checks its shared-memory guard.

Entry totals, both faulty bytes and three SHA-256 digests of the expected records are constants in `check.py`.
They were set before `launch.cpp` was written. The checker then compares the
measured launches with each other: every row against the row alone, every entry against the sum of its own rows.

The fault uses a row's place in its block of eight for its place in the batch. In the window of nine
rows with three per entry, local row 8 has 30 routes and moves from entry 2 to entry 0. IDs and weights
stay right, and only two bytes of the guarded record change:

| Record byte | Control block | Expected | Fault |
| --- | --- | --- | --- |
| 3704 | entry 0, byte 376 | 69 (`0x45`) | 99 (`0x63`) |
| 4728 | entry 2, byte 376 | 87 (`0x57`) | 57 (`0x39`) |

## Limits

The kernel has the indexing alone. Routes are inputs. A ballot and population count stand in for an indexed
shuffle, and a plain addition for an atomic one, which is enough because blocks do not overlap here. Logits,
scores, top-k, ties, pruning and weight normalisation are not covered. Nothing runs on a GPU.
