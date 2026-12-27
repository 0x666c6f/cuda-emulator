# K09 under factor commit in a ring of four entries

Manual CPU check of the start of Sparkplug's
`gdp_factor::a_slot_under_factor_commit_decodes_what_k09_does_on_full_states_bit_for_bit` at `daa208b9`: windows of one to three
rows, any of which may commit, with zero, one or two factor records replayed.

```sh
python3 tests/k09_replay/check.py SPARKPLUG_GIT_REPOSITORY
python3 tests/k09_replay/check.py --expected      # the oracle alone: nothing is built or launched
```

It exits with 0 or 1, and takes some forty seconds. The kernel, `launch.cpp`, the pins and the scalar oracle are those of
[k09_gdp](../k09_gdp/README.md); weights, inputs, start state and slot are those of [k09_window](../k09_window/README.md). Only
the ring has four entries.

The steps are the first 57 of the test's 160, from its own generator. Each runs on the ring bytes that the kernel left before.
32 steps replay no record, 17 replay one and 8 replay two. Step 56 is the first with two rows on two records.

**Step 3 is the edge.** Step 2 commits its third row, so two draft rows lie behind it. The first of them ends on position 64, and
is stored in full. Step 3 has to start there and replay one record, not two. No other of the 160 steps does this.

- **Two slots** take the steps, one with factor commit and one on full states. Outputs, gated reads, conv windows and every state
  stored in full must be the same bytes, through `spk_launch` and `spk_launch_alone`.
- **The oracle** follows all 24 heads in FP64, with no ring and no records: it goes on from the state after the row that
  committed. States and records must be within 2e-6 of it, relative to the largest value.
- **A gated read** must be within 2e-6 of the oracle's largest, plus 2^-24 of the size of what it sums (see below).
- **An output** must be a BF16 rounding of something within 1e-6 of what the kernel's own read gives, as in `k09_gdp/parts.py`.
  How many are not a rounding of anything within 2e-6 of the oracle's is printed: none.
- **Every byte** of the ring and of the records buffer that a row does not own keeps its value.
- **The layout** is printed by a copy of the kernel: room for seven records at a time, and nothing shares it.
- **A chain past the grid:** a faulty copy changes nothing in the other 56 steps. At step 3 it starts from entry 0 and takes the
  state in entry 1 for a record. The oracle predicts that wrong answer, and the copy gives it. Both the oracle and the comparison
  of the slots refuse it. `k09_gdp` has the same fault at a small shape, on ring bytes made by the oracle.
- **Two faults in the gated read alone**, with every ring byte as it should be. In one, row 1 of step 56 takes the gate of row 0:
  all its 24 reads are refused, and are those predicted. In the other, reads are 2^-17 (7.6e-6) too large: of steps 3 and 56,
  70 of 72 and 48 of 48 reads are refused. The two that pass have terms that cancel, so their limits are wide.
- **One changed value of a read** is refused at 1.02 of its limit and accepted at 0.98, at steps 3, 36 and 56, for the read with
  the widest limit and the one with the narrowest.

## The limit of a gated read

A read is `silu(gate) * sum(state * query)`. Two errors reach it, and both grow where the terms of the sum cancel: what the state
is off already, within its own bound, and the FP32 rounding of query, sum and gate. The limit is 2e-6 of the head's largest read
plus 2^-24 of the size, the largest over the rows of the state of `|state row| * |silu(gate)| / sqrt(128)`.

**The size term came after a failure.** A first version allowed 2e-6 alone. At step 3, row 2, head 19 the read was 4.9e-6 off, in
both slots alike. There the size is 431 times the largest read, and the true sum of absolute terms 252 times. At its worst
value the state brings 3.4e-6 and query, sum and gate 1.5e-6. The term was then added, so steps 0 to 13 do not test it.

**Steps 14 to 56 do.** The formula, the expected values and all 2736 limits were fixed before the first of those steps ran.

| Steps | Reads | More than 2e-6 off | The furthest, and its limit | Nearest to its limit |
| --- | --- | --- | --- | --- |
| 0 to 13 | 672 | 1 | 4.9e-6 of 2.8e-5 | 20 % |
| 14 to 56 | 2064 | 2 | 3.7e-5 of 4.2e-4 (step 36, row 0, head 0) | 25 % |

- Half of the limits are below 2.3e-6 and nine in ten below 2.7e-6. Nine are over 1e-5: there the check says little.
- No read uses more than some 25 % of its limit, so a tighter one would do. It is no proven worst case: a state at the edge of its own bound could
  break it.

## Limits

- The other 103 steps do not run, nor does the test's FP32 reference.
- The test holds outputs to a relative 1e-4 against its FP32 reference. That bound is not used here: at step 7 one output of
  4608, one BF16 step from the rounded FP64 oracle, puts the distance at 4.4e-4, for both slots. In steps 14 to 56 it is 1.0e-4
  at most.
- In 2 to 6 of the 24 heads, leaving the records out does not change row 0 of the next step: those heads forget their state.
- `expf` and `log1pf` are the host's, launches do not overlap, and a missing wait between them is not found.

It runs no GPU. It shows no device parity and counts for no production coverage.
