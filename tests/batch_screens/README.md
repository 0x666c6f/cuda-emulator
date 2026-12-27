# Head screens of a batch: one call, and entry by entry

Two tests of Sparkplug's `tests/batch.rs` ask that a batch's screen is its entries' screens:

| Test | Kernels | Head here | Shapes (entries x rows of each) |
| --- | --- | --- | --- |
| `the_head_screen_of_a_batch_is_its_entries_screens` | `k13_screen.cu` | 1040 x 1088 | all 16 of the test, 3 to 32 rows |
| `the_draft_screen_of_a_batch_is_its_entries_screens` | `l1_draft_screen.cu` | 512 x 4096 | all 8 of the test, 2 to 16 rows |

[check.py](check.py) runs these shapes on the CPU emulator through Sparkplug's `spk_k_head_screen` (`k13_head.cu`): each shape in
one call, then once per entry, with the rows and the control block of that entry alone. Both must give the bytes that `check.py`
works out in plain Python, so they also equal each other.

```sh
python3 -IB tests/batch_screens/check.py "$SPARKPLUG" --freeze   # builds and runs nothing
nice -n 15 python3 -IB tests/batch_screens/check.py "$SPARKPLUG"
```

`$SPARKPLUG` is a checkout with the source digests in `check.py`; it is only read. CTest does not run this: CI has no Sparkplug
checkout.

## What is compared

Approximate logits (with the drafter's count and block maxima behind them), candidate ids, exact logits, the drafter's picks, the
512 bytes of each control block, 4096 guard bytes on both sides of each, and the log of launches: kernel, grid, threads and shared
bytes. The inputs must not change, and what lies around the activations is NaN. Three runs per head: two fills of the output
memory, three seeds for the order of warps and lanes, and the block orders `ascending`, `descending` and `seeded:7`.

As in the Rust test, the activations of a shape are the first rows of one set, row 1 is zero, row 4 has a NaN and the values of
row 5 span binades. The control blocks start with an overflow flag and counts of 77. The main head has to clear and fill in its
own entry's, the drafter has to leave them. One head row has a scale that is NaN. It is a candidate of some activation rows, whose
entries alone get the numeric fault.

`check.py` holds one digest over the inputs, the expected bytes, the number of candidates and the predictions for the broken
copies. It was fixed before the first build.

## Broken copies

Each has a predicted first wrong place per shape, for the one call and for the calls entry by entry, and must be wrong exactly
there. Where the prediction is "equal", all bytes must match.

| Head | Copy | Seen by |
| --- | --- | --- |
| main | strides of entries and rows swapped | the one call, with more than one entry of more than one row |
| main | a NaN row, or an exact logit that is NaN, is the fault of entry 0 (two copies) | the one call |
| both | exact logits of the first row for every row | both, the calls entry by entry only with more than one row |
| drafter | every launch screens the first four rows | the one call, with more than four rows |
| drafter | every fault is that of entry 0 | the one call |
| drafter | picks in reverse | both, the calls entry by entry only with more than one row |

## What this does not show

- **Both tests stay open.** Sparkplug's Rust did not run: not the tests, not its backend.
- The test's other sizes: the vocabularies 81920 and 44800 are left out. So is the test's random data: the numbers here are made
  so that no step rounds. A rounding difference, `mma.sync`'s too, would not be seen.
- The margins are 24 and 96 in place of the test's 1.5, to fit these numbers.
- The launches of `head_rescore.cuh` and `l1_draft_screen.cu` are written `spk_launch` in temporary copies: g++ has no `<<<...>>>`.
  `SPK_L2_HINTS=0`, Sparkplug's own switch, selects plain loads.
- Blocks run one after another. A race between blocks or launches would not be seen.
- No GPU ran. This is no device parity and no coverage of a Sparkplug test.
