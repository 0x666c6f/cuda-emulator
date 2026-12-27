# K14 ranked draws on CPU

Run from the root of emulator #84 (`a8f740bd`). SPARKPLUG points to a local
Git repository with commit `daa208b9142bcdd594e85aae89a371ba24d63e94`.

```sh
nice -n 15 python3 -IB tests/k14_truncate/walk.py "$SPARKPLUG" --mutate
nice -n 15 python3 -IB tests/k14_truncate/walk.py "$SPARKPLUG" --sanitize
```

The runner uses GNU C++17 and Python 3. It reads eight SHA-256 checked input
blobs from the pinned commit, imports the existing K14 rational arithmetic
and Philox reference, and builds only the probe and its three runtime sources.
It does not run either previous fixture. All mutations use temporary copies.

## Source census

Line numbers refer to the pinned `kernels/k14_sample.cu`. The two previous
fixtures cover specified weight operations and limited equal-weight draws,
then chain verification and finite greedy selection respectively.

| Sites | Numeric contract | Boundary of this test |
| --- | --- | --- |
| 52–72, 77–120, 246–282 | Finite comparisons and integer ranks. The atomic slot order is unspecified. Distinct IDs give a deterministic order after sorting. | Small candidate lists, temperature 0.75 and min_p 0.125. No new full-vocabulary pre-pass, duplicate IDs, NaN ranking, custom capacity or overflow checks. |
| 84–90, 118, 252–258, 279, 538–544 | Divide each FP32 operand by temperature, then subtract, rounding separately. The fixed exp64 polynomial approximates real exp. Its prescribed binary64 operations can be checked exactly. | Only finite candidate scores. The reference weighs all scores before filtering, including those skipped below the kernel floor. No library exp substitution or weight-launcher rerun. |
| 121–149, 285–346 | Top-k before top-p. Ordered binary64 adds, one rounded multiply per threshold, exact widening and comparison. Philox uses unsigned integer operations and exact scaling of 24 bits. | New direct helper checks and candidate launches through both copies of the walk. |
| 155–196, 351–365, 498–533, 546–574 | Parameter checks, flags, record routing and launcher logic. | SAMPLE and SAMPLE with COUPLED but no records. No new malformed-parameter or record-generation cases. |
| 197–230, 367–400 | Chain verification uses integer bookkeeping and clears confidence. | No VERIFY calls. Weighted draws followed by commit in one launch remain untested here. |
| 403–491 | Finite draft normalization, acceptance and residual draws use ordered RN64 operations and 53-bit streams. | Nonuniform draft support, missing tokens, residual clipping and the zero-residual fallback remain separate. No approximation for nonfinite operands. |

`sampler_math.cuh` uses explicit rounded operations, floor and bit casts for
the polynomial. No approximate PTX exponential or fast reciprocal is required
by this slice. Unsupported instructions retain the adapter's traps.
This checks CPU results only. There is no device or production parity claim.

## Independent checks

The reference follows `sparkplug-core/src/sampler.rs` lines 176–230 and
`sampled_drafts.rs` lines 124–140. It builds rational prefixes, rounding to
nearest even after each addition. Binary searches choose the first prefix
at least as large as the rounded top-p threshold, then the first prefix
strictly above the rounded draw. No tolerance is used.

* 73 synthetic ranked rows compare retained count, sum bits and selected ID.
  Four directed rows distinguish equality at either threshold, a product
  halfway between binary64 values and summation order. Another 21 combine
  adjacent FP32 thresholds and k limits. Seed 0x1484 supplies 48 more rows.
  These helper inputs need not come from representable logits.
* 64 launcher calls compare tokens on screened rows with tied and unequal
  logits across four seeds, four truncation policies and both candidate
  routes. Output guards and all control bytes must remain intact.
* Two nonfinite sums must abort with the finite-operand diagnostic. This
  refusal belongs to the emulator. It does not specify CUDA NaN behavior.
* Four compiled faults must give their predicted wrong answers. Changing
  either equality rule shifts the retained prefix or selected token. Reversing
  the final sum moves it down one binary64 step. Skipping top-k changes ID 5
  to 7. A crash or build failure fails these comparisons.
