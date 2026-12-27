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
  arithmetic, so an error there can leave them equal. This fixture uses relative L2 thresholds of 1e-4 for states and
  1e-5 for gated reads, and at most one BF16 step for stored outputs above the small-value cutoff in `steps_apart`.
  Conv windows must agree exactly. The consumer's P-11 row (`gdp.rs:328`) requires equality across paths. Its separate
  check at lines 352–371 uses 1e-5 for normalized output before storage, not for gated reads.
- **Case 6 only** ends in states near 1e-44. For the frozen answers only, the final state comparison ignores individual
  differences of at most 2.5 times 2^-149 before computing the error norm. The denominator is unchanged. The log shows
  both the raw and tested distances. This allowance never applies to reads, checkpoints, mutations or path equality.
  The first development run failed here with raw distance about 0.0074. It printed the answer digest now in `FROZEN`
  as a mismatch. The expected digest was corrected after that run. The oracle and input bytes did not change.
  A different C math library may change the answer digest, so case 6 may fail the strict 1e-4 bound without the frozen-answer allowance.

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

## Isolated checks for the aligned path

```sh
python3 -IB tests/p11_decode/boundary.py SPARKPLUG_GIT_REPOSITORY
```

This manual check uses two fragments of the pinned `k10_prefill.cu` at `daa208b9`. It never launches a kernel or
changes the adapter. The ordinary emulator still refuses unknown instructions. The earlier
[K10 stop tests](../k10_prefill/README.md) identify each instruction by changing one private copy at a time.

- **L2 hint, line 586.** [PTX ISA §9.7.10.16](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)
  describes a cache prefetch. For the extracted `ahead` calls only, record the address with no data operation.
  Require the expected input or record allocation and element alignment. Independently enumerate the offsets by
  tensor segment and row for each of the seven aligned shapes, including duplicates when the first chunk is short.
  Compare head, stripe, warp, lane, chunk and byte offset with multiplicity. A one-past pointer must stop and a
  repeated first half must fail comparison. No cache contents, timing or general pointer validity are inferred.
- **Inverse norm, line 644.** At ordinary positive inputs, [PTX ISA §§9.7.3.13 and 9.7.3.16](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)
  bound reciprocal error by one ULP and reciprocal square root relative error by 2^-22.9. These bounds do not specify
  exact instruction bits. The selected inputs and seeds are normal, so flushing subnormals is immaterial.
  The [existing helper checker](../in_range/README.md) accepts each corrected stage only by consensus.
  The independent Python oracle uses fractions, exact midpoint tests and a rational bracket on the error limit.
  It rounds after each multiply or fused operation and checks the unique results against a separately rounded
  square root followed by a reciprocal. Both readings of one ULP used by the helper checker are admitted.
  Refuse an ambiguous intermediate even if later steps might coincide. For the FP32 epsilon input `358637bd`,
  replacing the two stages with a once-rounded inverse square root would change the low bit.
- **Remaining stops.** At lines 621–626 the fast SiLU calls a reciprocal on a denominator computed with `expf`.
  No exact device exponential or SiLU is inferred. Both fast helpers execute before their group fallback, so the
  later branches cannot authorize unchecked inputs. The producer warps at lines 666 and 668 and the other warps
  at 683 and 742 also reach different block synchronization sites. The [CUDA Programming Guide §5.4](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html)
  requires the same call for all participating threads. The emulator distinguishes these sites. Do not combine them
  or infer a fused result from these fragment tests.

Case 6 has all-zero reference gated reads and outputs. Its state comparison mostly probes decay near zero.
