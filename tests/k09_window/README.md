# K09 windows of 4 to 6 rows under factor commit

Manual CPU check of the shared-memory layout that [k09_gdp](../k09_gdp/README.md) leaves out: a gate's segments lie over its
weights and x, and there is still room for all seven factor records. With Nano's head, K09 takes it for 4, 5 and 6 rows.

```sh
python3 tests/k09_window/check.py SPARKPLUG_GIT_REPOSITORY
```

It exits with 0 or 1, and takes some ten seconds. The kernel, `launch.cpp`, the pins and the scalar oracle are those of `k09_gdp`,
unchanged.

The case is a short form of Sparkplug's `gdp_factor::a_slot_with_windows_of_up_to_eight_rows_decodes_what_k09_does_on_full_states`
at `daa208b9`. Weights, start state, inputs, the ring of nine entries, the mixer's place in an entry and the start position are
the test's: 24 heads, key 128, value 64, three updates, d_model 3072. A fixed script replaces its 200 random steps:

| Step | Rows | Records replayed | Records at a time | Bytes of 101376 |
| --- | --- | --- | --- | --- |
| 1 | 4 | 0 | 7 | 81520 |
| 2 | 8 | 0 | 6, over x | 96000 |
| 3 | 4 | 7 | 7 | 81520 |
| 4 | 5 | 3 | 7 | 89200 |
| 5 | 6 | 4 | 7 | 96880 |
| 6 | 6 | 5 | 7 | 96880 |

Step 2 only makes the seven records that step 3 needs. Every step commits its last row.

- **Two slots** take the steps, one with factor commit and one on full states. Outputs, gated reads, conv windows and every state
  stored in full must be the same bytes, through `spk_launch` and `spk_launch_alone`.
- **The oracle** follows all 24 heads in FP64, with no ring and no records. States and records must be within 2e-6 of it. An
  output must be a BF16 rounding of something within 2e-6 of the head's largest output in that row.
- **Every ring byte** outside what a row owns keeps its value. A draft row owns its record and its conv window.
- **The layout** is printed by a copy of the kernel, and must be the table's and the published rule's.
- **One fault:** a copy replays the records only if segments and x lie apart. It stages them in this layout and never applies them.
  Both comparisons must find that at step 3, the first with records to replay here. None of the ten cases of `k09_gdp` finds it.

## Limits

- The test holds outputs to a relative 1e-4 against its FP32 reference. That bound is not used here: at step 3 outputs
  one BF16 step from the rounded FP64 oracle put the distance at 1.6e-4, for both slots.
- A chain of 6, commits before the last row, 1 to 3 rows and a full state past row 0 in steps 2 to 6 do not run here.
- `expf` and `log1pf` are the host's, launches do not overlap, and a missing wait between them is not found.

It runs no GPU. It shows no device parity and counts for no production coverage.
