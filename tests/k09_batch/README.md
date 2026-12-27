# K09 over a batch of slots

Manual CPU check that one launch of K09 over many slots leaves what one launch a slot leaves, to the bit, and that both leave what
the mixer's equations say. The kernel, `launch.cpp`, pins and build are those of [k09_gdp](../k09_gdp/README.md), unchanged. That
fixture runs at most three slots and two heads.

```sh
python3 tests/k09_batch/check.py SPARKPLUG_GIT_REPOSITORY
```

It exits with 0 or 1, and takes half a minute on eight cores. With `--expected` it builds no kernel.

The shapes, inputs, ring bases, positions and commit rows are those of Sparkplug's
`batch::the_mixer_step_of_a_batch_is_its_entries_steps` at `daa208b9`: 24 heads, key 128, value 64, three updates, d_model 3072. Each
of the 13 shapes runs on full states and under factor commit.

| Ring entries | Slots x rows |
| --- | --- |
| 4 | 2x3, 3x2, 5x3, 8x1, 8x3, 9x2, 16x2 |
| 9 | 4x3, 3x4, 4x5, 3x6, 2x7, 3x8 |

- **One launch against one a slot:** outputs, gated reads and every ring byte are the same. The batch runs with its blocks ascending,
  descending and in a seeded order.
- **Both against the oracle:** `expected.cpp` follows the equations in FP64. States, records and reads are within 2e-6, conv windows
  are exact, every output is a rounding of something within 2e-6, and no other byte changes. Sparkplug's test has no such comparison.
- **What 2e-6 is relative to:** the largest value of a vector. A gated read can be a small sum of large terms, so there it is the
  largest sum of the terms' sizes. A decay `exp(-t)` may be off by `(4 + t) / 2^22` of itself.

### How the oracle bound was chosen

The first run failed the original 2e-6 relative bound before any fault was judged. Errors reached 1.8e-5 for
reads and 4.1e-6 for decays. Large terms can nearly cancel in a read, and relative error in a decay grows
with its exponent. The fixture owner changed the scaling of those two checks as described above, keeping
the inputs, reference answers, kernel and faults fixed. A diagnostic run measured a maximum of 1.5e-6
on the revised scale, so the second run confirmed a result already observed. The separate bitwise comparison
between batch and single-slot launches passed on the first run in all 26 cases and all three orders.

### Fault predictions

| Fault | Wrong in | One a slot |
| --- | --- | --- |
| `control`: slot 0's control block for all | all 26 cases | right |
| `u_rows`: slot e reads u from row e on | the 24 with more than one row | right |
| `out_rows`: slot e writes outputs from row e on | the same 24. Which slot's rows stay depends on the order of the blocks | right |
| `grid`: a chain of records goes on past a full state | 10, all under factor commit | **wrong alike** |

The oracle gives the wrong answer of each fault too, and the kernel's has to match it. `grid` shows what the comparison of one launch
with many cannot find.

## Limits

- Blocks run one after another, so slots never overlap in time. A race, or a missing wait, is not found.
- Each slot's ring is an allocation of its own with guards. In Sparkplug's test the rings lie end to end.
- `expf` and `log1pf` are the host's.
- One launch a slot is written out here. Sparkplug's `split_entries` does not run.

It runs no GPU. It shows no device parity and counts for no production coverage; the consumer's test stays open.
