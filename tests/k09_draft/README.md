# What a draft row of K09 writes

Manual CPU check of the case in Sparkplug's `a_draft_row_writes_only_its_factors_and_the_base_entry_is_only_read`
(`tests/gdp_factor.rs`): three rows under factor commit at Nano's mixer shape, in the ring of four entries that K = 2 has.

```sh
python3 tests/k09_draft/check.py SPARKPLUG_GIT_REPOSITORY
python3 tests/k09_draft/check.py --expected     # the oracle's answer alone, with nothing built or launched
```

It exits with 0 or 1. The kernel, `launch.cpp`, the pins and the scalar oracle are those of
[k09_gdp](../k09_gdp/README.md), unchanged. Weights, inputs, start state and ring layout come from the consumer test's own
formulas: 24 heads, key 128, value 64, d_model 3072, and the mixer is the second of two in an entry.

| Position | Entry 2, row 0 | Entry 3, row 1 | Entry 0, row 2 | Entry 1 |
| --- | --- | --- | --- | --- |
| 60 | full state | records | records | start state, only read |
| 61 | full state | records | full state: the row ends on 64 | start state, only read |

A record is the first 577 floats of a head's 8192. The other 7615 have to keep what was there. The second step runs on
the ring that the first one left.

- **The oracle comes first.** It works in FP64, and its other three ring entries are empty, so it cannot read them. A digest of its
  answer was put in `check.py` before the kernel's first launch. Another C library may round differently: that gives a note, not a
  failure.
- **Two slots** take both steps, one with factor commit and one on full states, through `spk_launch` and `spk_launch_alone`.
  Outputs, gated reads, windows and full states must be the same bytes, and all states and records within 2e-6 of the oracle.
- **Every ring byte** outside what a row owns keeps its value.
- **The layout** is printed by a copy of the kernel: nothing shares room, 94672 bytes.
- **One fault:** a copy also stores a draft row's full state, under its record. Outputs, reads and records stay right to the bit. Only
  the ring bytes past the records show it, and they must be the states that the oracle predicts there.
- **The comparison** refuses one changed bit in the start entry, just past a record, and in the other mixer's half of an entry.

## Limits

- No record is replayed: both steps start from a full state, as in the consumer's test.
- One and two rows do not run at this shape.
- A missing wait between launches is not found. `expf` and `log1pf` are the host's.

It runs no GPU. It shows no device parity and counts for no production coverage.
