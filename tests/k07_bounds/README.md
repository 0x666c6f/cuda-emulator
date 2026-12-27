# K07 group prefixes and route bounds

This manual CPU probe covers the route metadata of
`experts::a_window_takes_the_gemm_and_meets_the_reference`. Run from the
standalone emulator root with Git, Python 3.8+, GNU C++17 and a read-only
Sparkplug checkout at `eff3b1e192c37b7dc3b488ab34ab483c58a8927a`.

```sh
mkdir -p ../build/tmp
TMPDIR="$(realpath ../build/tmp)" timeout 90s nice -n 15 python3 -IB tests/k07_bounds/check.py "$SPARKPLUG_ROOT"
```

The driver checks the revision and three file hashes before compilation.
It reads `ExpP` from `k06_experts.cuh:26–49` and the plans from
`k06_experts.cu:276–295,1015–1020`. It runs the prefix writer, binary search
and route predicates of `k_expert_gemm` (347–348, 351–363, 368, 377–390,
397–408). It omits activation pointers at 400 and 405 and instruments the
branch before the metadata read at 402. See NOTICE for attribution.

## Independent expectations

In `experts.rs:200–224,231–247`, first appearance gives expert order 3, 0,
11, 7. Their 120, 1, 9 and 17 routes occupy 147 of 1200 slots. The probe
recreates only the live token and slot arrays. Each W1 chunk covers up to
96 routes and spans 11 items (256 tiles in sets of 24). Each W2 chunk
covers 48 routes at most in one item (48 tiles). Thus the first expert
takes two W1 chunks and three W2 chunks. Each other expert takes one each.

| Before expert | Route offset | W1 item | W2 item |
| --- | ---: | ---: | ---: |
| 3 | 0 | 0 | 0 |
| 0 | 120 | 22 | 3 |
| 11 | 121 | 33 | 4 |
| 7 | 130 | 44 | 5 |
| End | 147 | 55 | 6 |

The ten prefix words must match exactly. Sixteen unused words and the
two outer guards must retain `0xdeadbeef`. For every item, literal chunk
intervals and live batch counts check the lookup. One check per warp route
gives 1617 reads and 3663 inactive positions for W1, 147 and 141 for W2.

Changing only `r < cnt` to `r <= cnt` must first try entry 120, the next
expert's valid (token 40, slot 9). In ascending item order the first
partial chunk starts at 96 with 24 routes. Warp 0 reaches r = 24 at
item 11 in W1 and item 2 in W2. The observer stops before that read.
A missing or misplaced failure fails the probe.

Scope is serial CPU control flow. This skips the Rust test, launcher,
activation loads, arithmetic, stores, emulator scheduling and GPU execution.
It gives no reference output, device parity or timing evidence.
