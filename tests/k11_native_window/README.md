# K11 and K12 at the end of a native window

Manual CPU check of the case in Sparkplug's `the_native_window_reaches_the_last_row_through_a_shuffled_table`
(`tests/paged.rs`): a window of 1,048,576 positions in 4,096 pages, a step at the last position, and then a prefill of
32 rows from 524,287 across the old limit of 524,288. It was made from that test at `daa208b9`.

```sh
python3 tests/k11_native_window/check.py SPARKPLUG_GIT_REPOSITORY
python3 tests/k11_native_window/check.py --expected     # the oracle's answer alone, with nothing built or launched
```

It exits with 0 or 1, and takes about 35 seconds and eight processes of 0.8 GiB at once. The pins, the build and K12's scalar
oracle are those of [k12_smqa](../k12_smqa/README.md), unchanged. `probe.cpp` does the consumer test's launches, 17 in a run,
with inputs from its formulas, and takes the number of SMs. As there, a position that no row wrote holds 0xA5 in every byte, so
all of those tie in score.

- **The oracle comes first.** `expected.py` says what every field has to be, flat, through the shuffled table, and with each
  fault. It does not know the number of SMs. A digest of that was put in `check.py` before the kernels' first launch. Another C
  library may round K12's `exp` differently: that gives a note, not a failure.
- **To the bit:** all scores of both scans, every KV row and index key that is not that fill, with its place, the head weights,
  the indexer's inputs and all 33 selections. K12's outputs, in one launch and split, are within 1e-5 of the oracle, relative to
  the size of the terms, before they round to BF16.
- **With 20 SMs, as in k12_smqa, and with 48, as GB10 has.** Two scans and the split K12 size their launches by that number:

  | SMs | scan of the step | scan of the pass | blocks of a split row in K12 |
  | --- | --- | --- | --- |
  | 20 | 40 blocks | 20 blocks | 32, of 2 chunks |
  | 48 | 96 blocks | 48 blocks | 64, of 1 chunk |

  Both give the same bytes in every field.
- **The table** moves KV rows and index keys, and changes no other byte.
- **The consumer's own assertions** are made too, against the oracle instead of its Rust reference.
- **Two faults,** each in a copy, and each leaves in every field what the oracle said for it:
  - A page number that ends at 2,048 pages, as before the native window. Without a table nothing changes. Through the table both
    the comparison and the consumer's assertions refuse it.
  - A merge that adds the partial sums of 32 blocks at most. With 20 SMs no byte changes. With 48 the split K12 is wrong, and
    nothing else; both refuse it.
- **The comparison** refuses one changed bit in each of the nine fields.

## Limits

- K12 never reads the last row: no selection holds position 1,048,575. The last position scores below the ties, so it selects the
  2,048 positions before it, which the consumer's test allows. Those hold only the fill, so its own K12 output is at most 6e-17;
  the consumer's K12 check would pass with that output all zero, but the comparison here does not. That the last row is reached
  shows in its score, its KV row and its index key. The rows at 524,287 and 524,288 do select themselves.
- In K12 all blocks of a split row have a share in the sum that divides, but only the last one holds values that are not next to
  nothing. The order in which the blocks' values are added is hardly tested, with either number of SMs.
- The rules for `x_ln` and for the order of operations of the scores were read from `k11_dsa.cu` itself. For those two the oracle
  restates the kernel and is not independent. The consumer asserts neither.
- `paged.rs` is pinned by its blob, as the kernel files are. If the repository's HEAD has another one, that gives a note, not a
  failure. The consumer's Rust reference does not run.
- One layer and one slot, every page mapped. One seed of the thread schedule for each layout.
- Partial sums are seen only through the merged output. A missing wait between launches is not found. `expf` is the host's.
- No runner or CI job has it. It ran on aarch64 with g++ 13.3.0 only.

It runs no GPU. It shows no device parity and counts for no production coverage.
