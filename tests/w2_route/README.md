# W2 host selector at the pass boundary

This optional CPU fixture covers just the host selector associated with
`columns::w2_by_column_gives_the_bits_of_w2_by_row`. From the emulator root,
pass a read-only Sparkplug checkout at `eff3b1e192c37b7dc3b488ab34ab483c58a8927a`.
The check needs Python 3 and GNU C++17.

```sh
python3 -IB tests/w2_route/check.py "$SPARKPLUG_ROOT"
```

The driver checks the full SHA-256 of both consumer files under `crates/sparkplug-cuda`.
`tests/columns.rs` lines 275–315 provide the two layouts and the 1, 2, 600 and
700 row cases. The extra 601 case probes the first row count over the boundary.
The driver compiles the order enum, threshold and unedited `spk_columns_w2` from
`kernels/k08_columns.cu` lines 61, 423 and 761–770 alongside a private mutant.

## Frozen calls

For each layout, the columns of the table give the input bits (lines, queue).
All combinations are synthetic selector inputs. In particular a line call
without a queue is only a probe of this function, never a kernel invocation.

| Rows | 00 | 01 | 10 | 11 |
| --- | --- | --- | --- | --- |
| 1 | tile | tile | dependent line | dependent line |
| 2 | tile | tile | line | line |
| 600 | tile | tile | line | line |
| 601 | tile | GEMM | line | line |
| 700 | tile | GEMM | line | line |

Each trace must show one stage setup followed by one launch helper and its
returned status. Tile takes order 1 and AH 2. Line takes order 0 and AH 4.
Both propagate the crowded bit and return the recorder sentinel 17. Only the
marked calls are dependent. GEMM takes neither template arguments nor a
dependency argument and returns sentinel 23. Every call must forward the same
runtime, aligned hidden marker and row count. The queue pointer must be the
original counter for queue 1 and null for queue 0.

Replacing `>` with `>=` must break exactly the two 600-row calls in column 01.
Each must change from tile to GEMM with the corresponding status change.
Missing, extra, reordered or otherwise different records fail the check.

The stage setup, layouts, pointers and statuses are stand-ins. This does not
test caller reachability, the production ABI, launch geometry, kernels,
tensor arithmetic, sparsity, or the Rust comparison of h, y and out bytes.
It earns no original test credit and provides no device parity or timing evidence.
