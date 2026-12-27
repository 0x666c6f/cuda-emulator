# K14 chain verification on CPU

From the emulator root, point SPARKPLUG at a local Git repository containing
Sparkplug commit `daa208b9142bcdd594e85aae89a371ba24d63e94`.

```sh
nice -n 15 python3 -IB tests/k14_verify/verify.py "$SPARKPLUG" --mutate
nice -n 15 python3 -IB tests/k14_verify/verify.py "$SPARKPLUG" --sanitize
```

This standalone test needs little-endian Linux, GNU C++17 and Python 3.
It imports the eight source hashes and commit from the K14 weights check.
It reads blobs directly from Git, checks each SHA-256, then builds the
unchanged launcher with the local adapter and core. The translation unit
uses the existing arithmetic opt-ins and the GNU noinline attribute. Only
the fault tests edit temporary copies. No previous suite is run.

## Scope of the comparison

* In `kernels/k14_sample.cu:197-230`, VERIFY alone consumes supplied tokens.
  The Python reference uses the chain rule from `sparkplug-core/src/sampler.rs`
  (verify_commit and commit_path, lines 846-884). First disagreement determines
  acceptance. The earliest stop in the accepted prefix plus one token determines
  emission. A stop can move the commit row back without reducing acceptance.
  The test compares all 512 control bytes and eight token slots per call,
  including stale flags, padding, previous positions, ring movement, zeroed
  confidence and unused output slots. The probe checks adjacent guards.
* 450 cases enumerate rows 1 through 8, each legal draft count, each prefix
  length and each reachable first stop or no stop. Six directed cases cover
  the two Rust examples with and without a stop, repeated IDs, an unreachable
  stop, and the final stop slot. COUPLED without SAMPLE still uses VERIFY.
* Four CUDA-source boundary cases cover draft count equal to rows and far
  above rows (clamp and fault), excess stop count (scan only 16), and unsigned
  wrap before ring reduction. These are separate from the Rust contract, which
  asserts a valid draft count, slices the stop array and can check overflow.
* Six zero-temperature SAMPLE + VERIFY cases use finite integer scores.
  A scalar sort key selects the highest score then lowest ID. Two full-logit
  cases check stale overflow clearing and a tie across two pre-pass partitions.
  Four candidate cases check counts, ties and preservation of screen overflow.
  Two enter the COUPLED launcher with no draft records, taking plain_row
  and the second verifier at lines 367-400. Neither residual nor ordinary
  weighted draws execute. The test makes no claim about tree verification,
  device scheduling, GPU parity or production coverage.

Eight invalid calls must return SPK_E_INVALID (null runtime, arguments,
control, output, rows 0 or 9, missing full or candidate logits). With a
runtime the error must match and control and output must stay unchanged.
Three separately compiled faults must give exactly the predicted wrong
image. Replacing acceptance by the commit row changes 2 to 1, dropping the
second verifier's stop bit changes 7 to 5, and retaining full-logit overflow
changes 0 to 1. A crash or compilation failure fails the check.
