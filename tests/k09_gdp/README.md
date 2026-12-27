# K09 gated delta-product decode

Manual CPU check of Sparkplug's `spk_k_gdp_decode`. The unchanged `k09_decode.cu` and `k09_gdp.cuh` run on the emulator, and
[oracle.py](oracle.py), a scalar program that shares no code with them, says what has to be in memory afterwards. Every input
is synthetic.

From the repository root, on Linux with GNU C++17 and Python 3.9 or later:

```sh
python3 tests/k09_gdp/check.py SPARKPLUG_GIT_REPOSITORY
```

It reads the six Sparkplug files by blob, checks their SHA-256 and changes none of them.

| Exit | Meaning |
| --- | --- |
| 0 | Every case, refusal and fault below behaves as described |
| 4 | `UNRESOLVED DEPENDENCY`: the core lacks `atomicOr` or `cudaLaunchKernelEx`. No case ran. There is no stand-in for either |
| 1 | Anything else |

`atomicOr` is the core's [opt-in OR](../atomic_or/README.md), and `cudaLaunchKernelEx` is
[launch_ex.h](../launch_ex/README.md). This directory implements neither.

## Cases

Each runs through `spk_launch` and through `spk_launch_alone`, with three scheduler seeds.

| | Heads, dk, dv, updates, d_model | Rows x entries | What it is for |
| --- | --- | --- | --- |
| 1 | 2, 16, 4, 2, 32 | 2 x 2 | Two heads and entries, rings that wrap |
| 2 | 2, 16, 4, 2, 32 | 4 x 2 | Factor records written and replayed, a full state where the position is a multiple of 64 |
| 3 | 1, 64, 2, 1, 496 | 1 x 1 | All eight segments of a gate's sum |
| 4 | 1, 16, 2, 1, 32 | 4 x 3 | Two rings that cannot hold the step, beside one that can |
| 5 to 7 | 2, 128, 4, 2, 32 | 1, 2, 3 x 1 | The three templates for 16 threads a row, with ordinary numbers. 7 also has records |

**Cases 1 to 4 are exact.** The kernel adds in its own order, and a scalar program in another. The oracle therefore refuses
inputs unless every sum of the state, the records and the gated reads is the same in FP32 in every order, and every curve is
at a point that FP32 has exactly. What is left is one answer, compared to the bit, zero signs included.

**Cases 5 to 7 are ordinary.** They cover the bends of the curves, which the exact ones cannot. The oracle works in FP64. The
state, records and gated reads must be within 2e-6 of a head's largest value.

`out` is BF16 and is compared to the bit in every case. The oracle refuses inputs that put a value within 2e-5 of a tie.

Every byte of `out`, the records buffer and the rings is accounted for: what a step does not own keeps its old value. The
inputs and the guards around all buffers must not change.

## Refusals and faults

- **A ring too small for the step** raises `NUMERIC_FAULT` for its entry and keeps every byte. The contract does not say what
  `out` holds then, so it is not compared.
- **16 calls outside the kernel's limits** return the published status with nothing written.
- **25 copies of the kernel with one fault each** must build, finish and differ from the oracle. The output lists the cases
  that find each. A fault in a curve or an epsilon has to be found by an ordinary case.
- **The wrapper without either primitive** must fail to build for that reason alone, and an unrelated build error must not
  be reported as a missing primitive.

## PTX and load paths

The adapter replaces the PTX helpers of `common.cuh`. The check puts a trap on each path of K09 and lists the cases it stops,
so which of them run is measured, plain loads aside. In the third group, a copy of the kernel that uses the instruction must
stop with the emulator's own message and not give a number.

| Path | On the emulator |
| --- | --- |
| **Run by K09** | |
| `cp.async.cg` 16 bytes, `cp.async.ca` 4 bytes, commit, wait | Emulated. All seven cases run both sizes |
| Factor records staged at once | Emulated. Cases 2 and 7 |
| `atomicOr` on the control block | Emulated. Case 4 |
| Plain loads of the ring, slot and control block | Host loads. Their bounds are not checked |
| **In K09, run by no case above** | |
| Factor records staged in parts, over x | [parts.py](#records-in-parts) |
| Segments and vectors over `gate_w` and x | [parts.py](#records-in-parts), always together with the parts |
| **Unsupported: stops the process** | K09 uses none of these |
| `rcp.approx`, `rsqrt.approx`, `ex2.approx`, raw `cvt.rn.bf16x2` | No such instruction |
| `cp.async` with a byte count (`cp_async16z`, `cp_async4z`) | No such instruction |
| `createpolicy`, `ld.global` with an L2 hint | No such instruction |
| `__ldg` outside registered weights | Refused. This wrapper registers none |
| `cp.async` from an odd source, or never committed or waited for | Refused |
| **Accepted without effect: a wrong one is not found** | |
| `griddepcontrol.wait`, `griddepcontrol.launch_dependents`, `prefetch.global.L2` | Nothing happens |
| `__launch_bounds__`, `cudaFuncSetAttribute` | Nothing is checked |

One last copy has all of the fourth group wrong at once, and has to pass every case. That is a gap, not a feature.

## Records in parts

```sh
python3 tests/k09_gdp/parts.py SPARKPLUG_GIT_REPOSITORY
```

A window of many rows leaves no room for the factor records of a chain beside its other inputs. K09 then stages them where x
will be, as many at a time as fit there, and replays each part before the next. This second script has the same kernel,
wrapper and oracle, and shapes that take that path. It exits with 0 or 1.

| | Heads, dk, dv, updates, d_model | Rows | Chains, by entry | Numbers |
| --- | --- | --- | --- | --- |
| 1 | 2, 64, 128, 3, 5120 | 3 | 6 + 1, 6, none | Exact |
| 2 | 2, 32, 256, 3, 512 | 7 | 2 + 2 + 2 + 1, 2 + 2, 2 + 1, a commit row of 8 | Ordinary |
| 3 | 2, 128, 64, 3, 3072 | 8 | 6 + 1, a ring too small, 3 | Ordinary |

- **The path is measured.** A copy that prints its layout and each part has to agree with this table and with the layout rule,
  which the script works out on its own.
- **Case 3** has production's head and d_model, but 2 heads of its 24. The rings of 9 entries overwrite the records they replay.
- **Two entries must be refused** by the kernel with `NUMERIC_FAULT` and an unchanged ring, beside entries that run.
- **Five shapes for which no layout fits** are refused with the bytes of the last one tried, and nothing is written.
- **11 faults**, one a copy, must each be found: wrong, missing or reordered parts, a record more than x has room for, a missing
  wait or barrier, and segments stored too early. Only case 2 can find the record too many: the others stage the most
  there can be.
- **`out`** is compared with what the kernel's own gated reads make of it, since among so many values some are always next to a
  BF16 tie. Those may go either way. The reads are compared with the oracle as above.

## Limits

- **Curves:** `expf` and `log1pf` are the host C library's. Nothing here says what a GPU returns for them.
- **Time:** launches do not overlap, so a missing wait or stream dependency is not found. K09 reads its ring before that wait.
- **Shapes:** production's 24 heads do not run, and neither does the layout between the two that do: segments over x, but room
  for all records. Records in parts run in the generic template only.
- **Not covered:** the prefill kernels of K10, draft trees, weights and captures.

It runs no GPU. It shows no device parity and counts for no production coverage.
