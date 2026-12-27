# K10 prefill against K09 decode

Manual CPU check of property P-11: a prefill pass leaves the bits that decode reaches one row at a time.
[k09_gdp](../k09_gdp/README.md) and [k10_prefill](../k10_prefill/README.md) compare each kernel with an oracle, never the two
with each other. Kernels, `launch.cpp`, pins and builds are theirs, unchanged.

```sh
python3 tests/p11_decode/check.py SPARKPLUG_GIT_REPOSITORY
```

It exits with 0 or 1, and takes some fifteen seconds on eight cores. With `--expected` it builds no kernel.

The inputs are those of Sparkplug's `gdp::p11_holds_off_the_grid_for_loud_activations_and_into_the_same_entry` at `daa208b9`:
24 heads, key 128, value 64, three updates, d_model 3072, a ring of nine entries and these seven passes from entry 0.

| Case | Rows | Start | Into entry | Activations | Checkpoint |
| --- | --- | --- | --- | --- | --- |
| 0 | 16 | 48 | 1 | plain | after row 15 |
| 1 | 17 | 63 | 1 | plain | after row 0 |
| 2 | 31 | 7 | 0 | plain | none |
| 3 | 70 | 1000001 | 0 | plain | after row 62 |
| 4 | 70 | 15 | 1 | times 100 | after row 48 |
| 5 | 40 | 33 | 0 | times 1e4 | after row 30 |
| 6 | 33 | 0 | 1 | times 1e30 | none |

K09 takes one row a step around the ring. K10 takes the rows twice: in one pass, and in passes of 15, 2, 13 and 1 rows.

- **Same bits:** state, conv windows, checkpoint, outputs and gated reads must be K09's bytes, both times. No other ring entry
  may change, and the checkpoint buffer only if the pass reaches the grid.
- **The oracle** (`expected.cpp`) follows the equations in FP64, with no pass, ring or record. K09 and K10 share most of their
  arithmetic, so an error there keeps them equal. The bounds are the consumer's: 1e-4 for states, 1e-5 for gated reads, one
  BF16 step for stored outputs. Conv windows must be exact.
- **Case 6** ends in states near 1e-44, where FP32 rounds coarsely. Values within 2.5 steps of 2^-149 count as equal to the
  oracle there. That is the most the case's own decays can add up to.

| Fault in a copy | Where | Found by |
| --- | --- | --- |
| The checkpoint is saved a row early | K10 | K09's bits. It is the oracle's state of the row before. |
| Two values of a conv window swapped | K10 | K09's bits, in case 1 and not in case 0. The wrong bytes are predicted exactly. |
| A product rounded before its sum | K10 | K09's bits only: the oracle's bounds cannot see it. |
| The decay without its bias | both | The oracle only: K10 and K09 still agree. |

## Limits

- **The fused kernel does not run.** For 16 rows or more of this geometry the consumer's test takes `k_gdp_prep_scan`, which stops
  here at instructions the emulator does not have. The one pass gives K10 `u` two bytes off a word instead, and gets
  `k_gdp_gates`, `k_gdp_prep_rows` and `k_gdp_scan`. The short passes get `k_gdp_prep` and `k_gdp_scan`.
- `k_gdp_scan_rows`, decode windows of 2 to 8 rows and factor commit do not run here.
- `expf` and `log1pf` are the host's. Blocks run one after another, so a missing wait or a race is not found.

It runs no GPU. It shows no device parity and counts for no production coverage; the consumer's test stays open.
