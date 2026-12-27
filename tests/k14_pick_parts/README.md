# The greedy pick of K14 over the slices of a row, on CPU

At temperature 0, K14 picks the token of a row of logits in two steps: `k_pick_parts` picks within each
slice of the row, one block a slice, and `k_sample_verify` folds these picks. This runs both, unchanged,
through their own launcher in `k14_sample.cu` of Sparkplug `daa208b9142bcdd594e85aae89a371ba24d63e94`:

```sh
nice -n 15 python3 -B tests/k14_pick_parts/check.py --sparkplug "$SPARKPLUG" --mutate
nice -n 15 python3 -B tests/k14_pick_parts/check.py --sparkplug "$SPARKPLUG" --sanitize
python3 -B tests/k14_pick_parts/frozen.py
```

`$SPARKPLUG` is a local Git repository with that commit. It needs little-endian Linux, g++ (C++17) and
Python 3.9 or later. The pins of the eight source files come from `k14_weights`. Only faults edit a file, in a copy.

## What is compared

This fixture extends [k14_ids](../k14_ids/README.md). Both exercise the same greedy-pick test in
`sample.rs` (lines 475–522), using seed 77 for 36 calls and 72 rows. These calls count toward the same
consumer test. The earlier fixture checks the Rust reference result and which scratch slots were written.
This extension checks the id and value of each slice pick across three schedules and adds 221 edge calls,
including eight direct calls with empty slices. Both fixtures test loss of first-NaN preference.

For each call, in three orders of blocks and threads, every bit of:

- the eight token slots: a row's pick, or untouched behind the last row;
- all 512 picks of the pre-pass, id and value: a slice's pick, "nothing picked" for a slice without a number,
  or untouched where there is no slice;
- the 512 bytes of the control block: only the overflow flag of an earlier step may change, to 0.

The values come from `check.py`, which picks slice by slice. It also applies the rule of the consumer's test to
each whole row: in the order of the ids, a logit replaces the pick only when it is larger. Both must give the
same tokens. The logits must not change. Around each call's logits lie 64 values of 1e30, which would win.

- The 36 calls (72 rows) of `sample::the_greedy_pick_over_slices_of_a_row_is_the_pick_of_the_whole_row`, with
  its generator and vocabularies of 4096 to 262145, on 48 SMs. Two SHA-256 pin their logits and tokens.
  `frozen.py` makes both digests again, without the probe.
- 221 more: vocabularies around a thread round (32, 1024) and a slice (4096), on 1, 2, 20 and 48 SMs; 1 to 8 rows
  of ties, both zeros, NaN and both infinities; 64 slices, the most there is room for; and each of the 1024
  threads holding the pick once.
- Eight of these start the two kernels without the launcher, because its slices are never empty. An empty
  slice must leave "nothing picked".

## Faults

`--mutate` compiles eight faults, which must give exactly the values predicted for them, and at least one wrong
token: ties to the higher id, slices rounded down, a slice without an end, every row reading the first, a
smaller stride between rows, the last slice forgotten, the NaN rule applied to each slice, and the NaN rule left out.

Two more leave out a barrier of `block_fold_pick`. The result then depends on the order of the threads, so
only a wrong token in each of the three orders is asked for. The second barrier matters here only with more
than 32 slices and more than one row, thus on more than 64 SMs.

## Evidence for this proposal

The #132 batch ran only two K14 checks, `frozen.py` and `check.py --mutate`. The latter used the default `-O2`.
The fixture owner reported passing `--sanitize`, `-O0` and `-O3` runs on #128 and #131.
The #133 replay reused the #132 results after verifying identical executable sources and dependencies.

## What this does not show

Blocks run one at a time and threads change only at barriers and warp instructions. This is no evidence
on device memory order, timing or generated code. Draws at a temperature above 0, candidate lists, VERIFY and
the refusals of the launcher are left to `k14_weights`, `k14_truncate`, `k14_seeded` and `k14_verify`.
It gives no production coverage.
