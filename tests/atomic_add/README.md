# Unsigned atomic add and Sparkplug launch tests

CTest checks the old values and final sums of shared and global counters with
two blocks, two warps per block and three seeds. It checks refusal outside a
fiber, on null and misaligned pointers, in the shared guard and on weights.

The optional tests below use the original Sparkplug sources. Run from the
emulator root with a checkout matching the source hashes.

```sh
python3 -B tests/k01_launches.py "$SPARKPLUG" --falsify
python3 -B tests/atomic_add/routes.py "$SPARKPLUG"
```

* K01 keeps its own embedding test and uses the core vector constructor,
  as does K05. Neither the K01 kernel nor its adapter needs an atomic.
* K05 uses the opt-in indexed shuffle and unsigned add. Two selection blocks
  consume supplied logits. The first entry ends inside a block. Check both
  route count paths, wraparound, exact IDs, weight bits and the full grouped
  record after fill. Only the expected scratch clear runs synchronously. Gate
  kernels abort and the external linear launcher returns unsupported.
* K06 maps only `spk_launch_alone` in this file to the existing CPU launch.
  Mode 0 uses checked weight loads. A one-SM fixture checks empty and nonempty
  W1 and W2 queues, absent markers and the exact slot written with zero scales.
  This checks dispatch and ticket consumption, not general expert arithmetic.

The router must catch a missing update and the batch test must catch returning
the new value. The tests do not emulate streams, L2, timing or device ordering.
They give no engine or device coverage credit.
