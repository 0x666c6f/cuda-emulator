# W25 prefill GEMM eligibility

This manual CPU test isolates the host decision in
`experts::a_window_takes_the_gemm_and_meets_the_reference`. From the standalone
emulator root with Python 3.8+, Git and GNU C++17, provide a read-only Sparkplug
checkout at `eff3b1e192c37b7dc3b488ab34ab483c58a8927a` and an empty sibling build directory.

```sh
mkdir -p ../build/tmp
TMPDIR="$(realpath ../build/tmp)" timeout 90s nice -n 15 python3 -IB tests/w25_gemm/check.py "$SPARKPLUG_ROOT"
```

The driver verifies the commit and four file hashes. It extracts the unchanged
`ExpP` definition from `k06_experts.cuh:26–49` and the constants, plans and
`xg_fits` from `k06_experts.cu:276–295,1011–1028`. See NOTICE for W25 attribution.

## Expected decisions

- In `experts.rs:28–31,139–177,231–248`, 120 rows fit the full chunk. The W25 prefill
  call has no line rows and can reach the GEMM check (`k06_experts.cu:1063–1095,1122`).
  Row count never enters the predicate directly. Capacity is the smaller of 12 records
  and 120 × 10 slots, independent of how many experts receive routes.
- At 4096 × 768 each matrix uses 786,432 code bytes and 98,304 scale bytes
  (`layouts.rs:179–187`, `k06_experts.cuh:71–76,95–121`). The window should pass.
  Ten separate refusals halve the required unit of alignment for one operand at
  a time. A second positive uses the least restrictive legal alignments together.
- Each 256-column window needs 64 code bytes and eight scale bytes per output row,
  plus 512 activation bytes per route. W1 uses 384 output rows and 96 routes,
  W2 uses 768 and 48. This gives 76,800 and 79,872 bytes before two four-byte
  prefix entries per group and a final pair. The table in the probe checks literal
  byte totals and both decisions below, at and above each 98,304-byte limit.

| Plan | Last fitting group count | First refusal |
| --- | ---: | ---: |
| W1 | 2687 | 2688 |
| W2 | 2303 | 2304 |

W2 always needs 3,072 bytes more, so a W1-only refusal cannot occur. The mutant
removes just the W2 memory check. It must falsely accept exactly 2304, 2686 and
2687 groups in the table. The other 15 outcomes must stay unchanged. Any
unexpected decision or byte count fails the run.

The perturbed descriptors and large group counts are synthetic predicate inputs.
They need not pass the earlier record validation or fit this window. No buffers
are dereferenced. This test does not execute the Rust test, launcher, kernel,
reference arithmetic or a GPU. It gives no device parity or timing evidence.
