# Sampled drafts of the L1 draft head on CPU

From the emulator root, point SPARKPLUG at a local Git repository containing
Sparkplug commit `daa208b9142bcdd594e85aae89a371ba24d63e94`.

```sh
nice -n 15 python3 -IB tests/l1_draft_draw/draw.py "$SPARKPLUG" --mutate
nice -n 15 python3 -IB tests/l1_draft_draw/draw.py "$SPARKPLUG" --sanitize
```

Needs little-endian Linux, GNU C++17 and Python 3. Not registered in CTest. The
runner reads the nine SHA-256 checked blobs that the L1 route check pins, makes
that check's six launch rewrites (`<<<...>>>` to `spk_launch`) in a private copy
and changes nothing else. It imports the rational arithmetic and Philox reference
of `k14_weights` and the small heads of `l1_route`, and runs neither suite.

## What was left, and what this adds

`k_pick_draw` draws a sampled draft and writes the record that K14 later tests a
row against. `l1_route` and `k13_k03_route` refuse it, and the K14 fixtures use
synthetic records. The consumer's row for it is
`m2_l1::a_sampled_draft_is_the_cpu_draw_over_the_candidates_of_the_backend`.

The reference follows `sparkplug-core/src/sampled_drafts.rs` (`draft_dist`,
`draw_draft`, `store_draft`) and `sampler.rs`, rounding a rational to nearest even
after each operation. 50 calls make 100 launches and 370 drafts. After each launch
all control blocks, fault blocks and both generations of every record are
compared, with half a slot of guard on each side, under three warp schedules and
two fills. Inputs must stay unchanged. No tolerance.

* **The row's pattern.** Four entries and three drafts: the first entry asks for
  the confidence, the second begins in generation 1, the last has no records. Six
  calls with the row's five distinct temperature and min_p pairs, on synthetic
  candidates.
* **Draw.** The variate one unit in the last place under a prefix sum, on it and
  one unit over it. The positions cross 2^32 and wrap at 2^64.
* **min_p.** On a weight, one float to each side, above 1, NaN, and the 0.005 floor
  between two adjacent logits.
* **Order.** Tied logits and signed zeros, behind a shortlist that reverses the ids.
* **Size.** 1, 2, 127, 128, 129, 511 and 512 kept candidates.
* **No distribution.** No candidates, NaN and infinite logits, quotients past
  binary32, no records, and a temperature of zero, below zero or NaN.
* **Records.** All seven drafts, both generations, later drafts emptied by the first
  one, and the generation being read left alone.
* **Launcher.** Four calls through `spk_m2_draft_head_screen`: screen, selection,
  INT4 rescore and draw, on 32-row heads with integer logits.

`--mutate` compiles thirteen faults. Each must give exactly the wrong image the
reference predicts for it. A crash or failed build does not count.

A sum of at most 512 binary32 weights of at least 0.005 has no rounding in
binary64. So the order of the sums cannot matter here, and the runner checks that.

## Limits

* The confidence uses `expf`, which is the host's here. It is compared exactly only
  where all logits are equal or there is no answer. Elsewhere it only has to lie in
  (0, 1].
* The row's own heads are not run. Candidates are synthetic, or come from the small
  heads above. The Rust definition is transcribed, not executed.
* The row's 1024 x 576 case is not covered: 18 groups of 32 columns are no multiple
  of 16, so its rescore is the tensor core's `k_rescore_mma`. The launcher calls here
  take `k_rescore_u4` only.
* The row's case with a NaN row and a zero row in one call is not reproduced. A NaN
  row runs alone here, and no zero row is run.
* The fallback to the last token, when rounding leaves the variate at the total, is
  not reached. More than 512 candidates are not run: the launcher refuses such a cap.
* No duplicate ids behind a shortlist, GPU parity or production coverage.
