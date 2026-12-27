# K14 weighted draws behind sampled drafts on CPU

From the emulator root, point SPARKPLUG at a local Git repository containing
Sparkplug commit `daa208b9142bcdd594e85aae89a371ba24d63e94`.

```sh
nice -n 15 python3 -IB tests/k14_residual/residual.py "$SPARKPLUG" --mutate
nice -n 15 python3 -IB tests/k14_residual/residual.py "$SPARKPLUG" --sanitize
```

Needs little-endian Linux, GNU C++17 and Python 3. The runner reads the eight
SHA-256 checked blobs that the K14 weights check pins, and launches the
unchanged `spk_k_sample_verify`. It imports the rational arithmetic and Philox
reference of `k14_weights`, the ranked walk of `k14_truncate` and the chain rule
of `k14_verify`, and runs none of those suites. Up to four compilers run at once.

## What was left, and what this adds

The census in `../k14_truncate/README.md` leaves `kernels/k14_sample.cu:403-491`
and weighted draws committed in the same call. This test covers both. The
reference follows `sparkplug-core/src/sampled_drafts.rs` (`coupled_draw` and
`Records::vouched`), rounding a rational to nearest even after each
operation. The variates are exact 53-bit integers over 2^53. No tolerance.

81 launches, 290 rows. Each compares all 512 control bytes, eight token slots
and two guards. Inputs must stay unchanged. Unused record words and the slot
behind the last screened candidate are NaN.

* **Thresholds.** For both the acceptance and the residual draw, one record puts
  the threshold exactly on the variate, and one puts it at most 2^-50 above.
* **Residual.** A share larger than the target's (clipped), tokens missing from
  the record, tokens only in the record, drafts cut by min_p, top-k or top-p,
  a repeated ID, and a draft its record does not hold.
* **Zero residual.** Both fallbacks. The one that returns the draft needs a
  negative record weight. No draft head writes that. It only reaches the branch.
* **Which rows are coupled.** Generation bit, stale position, a changed earlier
  draft, draft count, zero drafter temperature, an empty record before a full
  one, no COUPLED bit, and full logits. Each seed is chosen so that ignoring
  the rule would change a token.
* **Limits.** A record size above 512, 2,049 kept candidates, temperature 1.25.
* **Seeded.** 48 launches of four rows, three behind nonuniform records, at four
  temperatures and two min_p. Half also run VERIFY.
* **Commit.** 12 SAMPLE + VERIFY calls with unequal weights and no records, four
  of them over 4,097 full logits in two pre-pass partitions.

A minus infinity logit drops its token. A best logit that is infinite or NaN is
taken without a draw. A NaN record weight aborts with the finite-operand
diagnostic. That refusal belongs to the emulator, not to CUDA.

`--mutate` compiles nine faults. Each must give exactly the wrong image the
reference predicts for it. A crash or failed build does not count.

## Limits

* Two branches are not reached: the last positive token when rounding leaves
  the final prefix at or below the variate, and equality of target and draft
  share as a distinct outcome (both tests accept there).
* The draft head that writes the records is not run. Records are synthetic.
* No duplicate candidate IDs, multi-block scheduling, tree verification, GPU
  parity or production coverage.
