# Two rows of the draft head's screen: twelve column ranges, and a NaN row next to a zero row

Two rows of Sparkplug's `tests/m2_l1.rs` that no fixture ran, on the CPU emulator:

| Row | Head | Activation rows | Cap, margin, seed | What it is about |
| --- | --- | --- | --- | --- |
| `one_row_on_the_integer_path_with_twelve_column_ranges` | 256 x 1536 | 1 | 32, 1.5, 12, no shortlist | 48 groups of columns in 12 ranges of 4 |
| `a_nan_row_proposes_nothing_and_a_zero_row_ties_everywhere` | 256 x 512 | 3 | 16, 2.0, 17 | row 1 is NaN: no candidate and a fault. Row 2 is zero: all tie, ids 0 to 15, pick 0 (1000 in the shortlist) |

`check.py` makes each row's tensors from its seed and gives them to `spk_m2_draft_head_screen` (`l1_draft_screen.cu`) with the
arguments of the test, then to `spk_k_head_screen` (`k13_head.cu`). Sparkplug's own launchers run `k_q2_screen<1>` or `<3>`,
`k_q2_select`, `k_rescore_u4` and `k_pick`, then `k_linear_u4` and `k_head_post`. It needs a git repository of Sparkplug with the
commit that `tests/k13_k03_route` pins (`daa208b9`), and is run by hand:

```sh
python3 -IB tests/l1_twelve_and_nan_rows/check.py --predict
nice -n 15 python3 -IB tests/l1_twelve_and_nan_rows/check.py SPARKPLUG_GIT_REPOSITORY [--falsify]
```

`--predict` compiles and runs nothing. It holds the oracle to the pins in `check.py`: digests of the tensors and of all expected
bytes, and for each broken copy the assertions that must fail. The other calls do that first and stop if a pin does not hold.

Each row runs 18 times: two fills of the output memory, three seeds (the order of warps and lanes) and the block orders
`ascending`, `descending` and `seeded:7`. Compared are all bytes of the approximate logits and block maxima, candidate ids and
terminator, exact logits, picks, the control block with its fault flag and the trunk's `cand_count`, the logits and picks of the
full head, 512 guard bytes on both sides of each output, and the log of launches. The inputs must not change. Then `asserts`
repeats the assertions of the tests and of `check` in `m2_l1.rs` on the bytes that came out, the relative gate of 2e-3 too.

## The full head runs one row at a time

The Rust test calls the full head once for all rows. For three rows that is `k_linear_u4_rows`, which `tests/k13_k03_route`
refuses. Here the full head is called once per activation row, through `k_linear_u4`. Sparkplug's source says that both give the
same bits; **this fixture does not check that**. The call with three rows is made too, and must be refused without a result.

## Where the numbers come from

- `tensors.py` is written from Sparkplug's Rust: the test's generator, the INT4 and the Q2 quantizer and their layouts. It repeats
  the worked examples of Sparkplug's unit tests. No Rust runs here.
- `check.py` unpacks those bytes by the definition of the layouts. The logits have two oracles that share no code and must agree
  on every head row: `rescore`, in integers and FP32, and `solve_row` of `tests/k13_k03_route`, in exact fractions.
- `reference` is the CPU definition that the gate and the pick use.
- Which NaN is not compared. `route.cpp` writes any NaN of the three logit outputs as `0x7FC00000`, as `tests/l1_route` and
  `tests/k13_k03_route` do. The Rust test takes any NaN too. The emulator's own is `0x7FFFFFFF`.

## Broken copies (`--falsify`)

Each copy has to give exactly the bytes that the oracle predicts for it, on both rows, and fail exactly these assertions:

| Copy | Twelve ranges | NaN and zero row |
| --- | --- | --- |
| L1 leaves out the last column range | bits of the full head, gate, pick of the CPU and of the full head | row 0: bits of the full head, gate |
| L1 and K03 leave it out | gate, pick of the CPU | row 0: gate |
| L1 with eight ranges for twelve | bits of the full head | unchanged |
| a NaN row's empty mask reaches the next row | unchanged | row 2: ids, terminator; candidates (0, 16) |
| an empty row raises no fault | unchanged | `flags_out` |
| L1 counts in the trunk's place | `cand_count` | `cand_count` |

Before anything is compiled, the logit of every candidate has to move when the last range is left out. The zero row cannot see
that: its logits are zero with any ranges. If both sides leave the range out, their bits agree, and only the gate notices. With
the leaked mask the fault flag does not help, because the NaN row has raised it already in the same control block.

## What this does not show

- **Both rows stay open.** Sparkplug's Rust did not run: not the tests, not its backend, not its CPU reference.
- `k_linear_u4_rows`, which the second row needs (above).
- `mma.sync` of `k_linear_u4` is the tested C++ of `tests/k03_int_mma`, put into a temporary copy as `tests/k13_k03_route` does.
- Whether an update is fused. The products fit in FP32, so both ways give the same bits.
- Races between grids, dependent launches, time.
- No GPU ran. This is no device parity and no coverage of a Sparkplug test.
