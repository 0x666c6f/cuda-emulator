# K05 BF16 gate through grouped routes

This manual CPU test includes the public, unchanged `k05_router.cu` and calls
`spk_k_router_topk` with BF16 gate weights and activations. It does not supply
precomputed logits. Only the test translation unit opts into the unsigned
vector constructor, indexed shuffle and unsigned atomic add.

## Run

Use a little-endian Linux host with Python 3.9+ and GNU C++17. The core needs
`SPARKPLUG_EMU_ATOMIC_ADD_U32` support in addition to the constructor and
shuffle. From the emulator root, point `SPARKPLUG_ROOT` at a public Sparkplug
checkout. The runner verifies the five file hashes in `check.py` and stages
only those inputs in a temporary directory. No model or CUDA toolkit is needed.

```sh
timeout 180s nice -n 15 python3 -B tests/k05_router/check.py "$SPARKPLUG_ROOT"
```

The check uses the consumer's no-hint mode (`SPK_L2_HINTS=0`). The adapter
registers per-kernel shared storage and read-only bounds, forwards to the
emulator launcher and handles only K05's exact zero-fill of the group tail.
The launcher trace counts the three small gate specializations, batched gate,
selection, fill and host tail clear, in that order.

| Rows | Width | Entry rows | Expected path |
| ---: | ---: | ---: | --- |
| 4 | 35 | 0 | Commit row 2 only, 1-row gate, cooperative selection |
| 3 | 35 | 0 | 3-row gate, unpruned top four |
| 8 | 35 | 2 | 8-row gate, four counters and fused grouping |
| 11 | 35 | 0 | 8 + 3, explicit tail clear and separate fill |
| 33 | 264 | 3 | Batched gate with shared copies, gate clears tail, two fill steps per expert |

For 37 experts the scalar oracle takes integer dot products. The inputs are
exact BF16 values. Logits are 0, 32 or 64, so the FP32 sigmoid is exactly
one half or one. Selection sorts by biased score, breaking ties by expert ID.
Pruning orders by unbiased mass with a strict half-mass cutoff. The oracle
groups kept routes in expert, token and slot order. All five shapes run with
scheduler seeds 1, 17 and 103. The comparison covers the full trace, logits,
IDs, scaled weights, groups including scratch, eleven control records, unused
bytes, exterior guards and echoed inputs.

## Negative controls and boundaries

- Dropping the last weight column changes the first logit from 64 to 32.
  The first difference is guarded logits byte 130, 128 to 0.
- Using eleven rows per entry instead of three changes the first active count
  from 13 to 29 at guarded control byte 888. Each faulty run must also match
  the complete alternate prediction.
- A non-batched wide gate requires the inline PTX load at `k05_router.cu:110`.
  The Python runner refuses that case before starting the executable. The
  adapter's existing stop remains a second guard for a direct caller.

To check only the refusal, without compiling or executing any native code:

```sh
python3 -B tests/k05_router/check.py --wide-refusal-only "$SPARKPLUG_ROOT"
```

The check pins the adapter and router, compares both shape tables and assumes
the adapter's aligned inputs and non-null control block. For the 1 × 16 case
the launcher selects the small gate and thread zero would issue the load.
The runner must raise `WideDecodeUnsupported` with zero launch attempts.
Forcing the predicate off must produce exactly one attempted launch into a
mock with the same case, seed and input bytes. Neither path starts a child.
The boundary cases also distinguish the batched gate at 48 KiB from fallback
one 16-byte word beyond that width. This is a runner check only.

The separate K03 linear fallback returns unsupported. Default L2-hinted PTX,
general streams, unrelated shapes, device arithmetic and performance are
outside this synthetic check. See `kernels/k05_router.cu` lines 82–205,
210–475 and 478–564, and `kernels/common.cuh` lines 365–396.
