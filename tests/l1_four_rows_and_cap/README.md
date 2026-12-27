# Two rows of the draft head's screen: four activation rows, and more candidates than rescoring blocks

Two rows of Sparkplug's `tests/m2_l1.rs` that no fixture ran, on the CPU emulator:

| Row | Head | Activation rows | Cap, margin, seed | What it is about |
| --- | --- | --- | --- | --- |
| `four_rows_on_the_integer_path` | 1024 x 1024 | 4 | 64, 2.0, 14 | each row has its own screen, candidates (43, 11, 44, 19) and rescore; 8 column ranges |
| `the_largest_cap_with_more_candidates_than_rescoring_blocks` | 2048 x 512 | 2 | 512, 3.0, 15 | 103 and 460 candidates for 128 blocks: on row 1 the blocks of `k_rescore_u4` loop; 4 column ranges |

`check.py` makes each row's tensors from its seed and gives them to `spk_m2_draft_head_screen` (`l1_draft_screen.cu`) with the
arguments of the test, then to `spk_k_head_screen` (`k13_head.cu`). Sparkplug's own launchers run `k_q2_screen<4>` or `<2>`,
`k_q2_select`, `k_rescore_u4` and `k_pick`, then `k_linear_u4` and `k_head_post`. It needs a git repository of Sparkplug with the
commit that `tests/k13_k03_route` pins (`daa208b9`), and is run by hand:

```sh
python3 -IB tests/l1_four_rows_and_cap/check.py --predict
nice -n 15 python3 -IB tests/l1_four_rows_and_cap/check.py SPARKPLUG_GIT_REPOSITORY [--falsify]
```

`--predict` compiles and runs nothing. It holds the oracle to the pins in `check.py`: digests of the tensors and of all expected
bytes, and for each broken copy the assertions that must fail. The other calls do that first and stop if a pin does not hold.

Each row runs 18 times: two fills of the output memory, three seeds (the order of warps and lanes) and the block orders
`ascending`, `descending` and `seeded:7`. Compared are all bytes of the approximate logits and block maxima, candidate ids and
terminator, exact logits, picks, the control block, the logits and picks of the full head, 512 guard bytes on both sides of each
output, and the log of launches. The inputs must not change. Then `asserts` repeats the assertions of the tests and of `check` in
`m2_l1.rs` on the bytes that came out, the relative gate of 2e-3 too.

## The full head runs one row at a time

The Rust tests call the full head once for all rows. For two to four rows that is `k_linear_u4_rows`, which
`tests/k13_k03_route` refuses. Here the full head is called once per activation row, through `k_linear_u4`. Sparkplug's source
says that both give the same bits; **this fixture does not check that**. The calls with all rows are made too, and must be
refused without a result.

## The third row has no result

`at_the_draft_heads_shape_the_candidates_carry_the_full_heads_logits` compares L1 with the full head on 44800 x 3072. There,
`k_linear_u4` has one column range, so a warp goes through 24 lines of scales in one line of shared memory. The numbers would
depend on the order of the lanes, and `tests/k13_k03_route` refuses that launch. `check.py` asks for it, with one and with two rows,
on zeros and without L1, and requires the refusal. L1 itself was not run at that shape.

## Where the numbers come from

- `tensors.py` is written from Sparkplug's Rust: the test's generator, the INT4 and the Q2 quantizer and their layouts. It repeats
  the worked examples of Sparkplug's unit tests. No Rust runs here.
- `check.py` unpacks those bytes by the definition of the layouts. The logits have two oracles that share no code and must agree
  on every head row: `rescore`, in integers and FP32, and `solve_row` of `tests/k13_k03_route`, in exact fractions.
- `reference` is the CPU definition that the gate and the pick use.

## Broken copies (`--falsify`)

Each copy of L1 has to give exactly the bytes that the oracle predicts for it, on both rows, and fail exactly these assertions:

| Copy | Four rows | The largest cap |
| --- | --- | --- |
| a lower rung of the ladder: 6 ranges for 8, 3 for 4 | all rows: bits of the full head | both rows: bits of the full head |
| every row is rescored with row 0's activations | rows 1 to 3: bits, gate, picks | row 1: bits, gate, picks |
| a block rescores one candidate only | unchanged | row 1: bits, gate, picks |
| row 3 is screened with row 2's activations | row 3: approximate logits, ids | unchanged |
| the pick is not looked up in the shortlist | all rows: picks | both rows: picks |

A wrong number of ranges passes the gate of 2e-3 against the CPU. Only the comparison of bits with the full head sees it. On row 0
of the largest cap the two best logits are too close for the test to compare the pick with the CPU's.

## What this does not show

- **All three rows stay open.** Sparkplug's Rust did not run: not the tests, not its backend, not its CPU reference.
- `k_linear_u4_rows`, which the tests need for their full head (above).
- `mma.sync` of `k_linear_u4` is the tested C++ of `tests/k03_int_mma`, put into a temporary copy as `tests/k13_k03_route` does.
- Whether an update is fused. The products fit in FP32, so both ways give the same bits.
- Races between grids, dependent launches, time.
- No GPU ran. This is no device parity and no coverage of a Sparkplug test.
