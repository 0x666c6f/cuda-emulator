# Which operations fuse in K03 INT4 decode?

Run on little-endian Linux with GNU C++17 and Python 3.12 from the emulator root.
The argument is a local Sparkplug Git repository containing commit
`daa208b9142bcdd594e85aae89a371ba24d63e94`.

```sh
python3 -IB tests/k03_decode_ffma/check.py SPARKPLUG_GIT_REPOSITORY
```

This tests a **known difference**. The unchanged `spk_k_linear_decode` in the
CPU adapter rounds each multiply separately with `-ffp-contract=off`. A prior
local NVCC 13.0.88 build (`-arch=sm_121a -O3`) emitted two FFMA instructions
per component at `k03_linear.cu:127–130`. The final machine code, including
the contraction of the zero-point subtraction, determines the comparator.
No CUDA build or device run is needed here.

## One launch

The test reads the nine pinned blobs and checks compiler dependencies using
the manifest from `k03_batch_prefetch`. Batch and FP8 link to resolve real
launcher references. The only permitted call is `k_linear_decode<W_INT4>`
with two activation rows, N=16, K=256, two splits and FP32 output. A launch
guard checks this before forwarding to the normal adapter. The adapter uses
plain weight loads and omits prefetch and launch hints as in `k03_primitives`.

For each output channel the input tuple is (prior code, current code, zero
point, scale numerator). Scale is numerator / 128 in both groups. Only
column 0 of each 32-column group can have a nonzero weight code.

* Group 0 starts the total at prior code × 1024 × scale, with zero point 0.
* Group 1 sees activations 1024 and ±2⁻¹², giving their exact sum sx. Its dot
  product c is current code × 1024. The small activation multiplies code 0.
* Groups 2 through 7 contribute zero. Both active groups share the first
  split. BF16 to FP16 conversion, the one-term products, group 0, and adding
  the second split are exact. No assumption about general MMA summation is needed.

## Expected results

The Python oracle uses signed integers in units of 2⁻¹² before scaling and
2⁻¹⁹ afterwards. It rounds to 24 significant bits at each required boundary,
ties to even. For the nested case it rounds c − zero × sx once, then rounds
scale × corrected + total once. The two partial controls split one FFMA each.
Three scalar companions use the emulator's explicit `fma_rn` outside the kernel.
All 128 words must match the corresponding oracle exactly.

| First activation row | Kernel | Outer only | Inner only | Nested |
|---|---|---|---|---|
| Inner witness | ba800000 | ba800000 | baa00000 | baa00000 |
| Outer witness | b9800000 | b9810000 | b9800000 | b9810000 |
| Both | ba800000 | ba810000 | baa00000 | baa14000 |
| Neither | ba000000 | ba000000 | ba000000 | ba000000 |

Across 32 outputs, 24 kernel, 12 outer-only and 20 inner-only words must
differ from nested. These counts describe the selected witnesses alone.
The test refuses invalid codes, zero points, scales, record lengths, directed
rounding and other splits. It also checks that a dependency list missing
the production file fails. These are fixture restrictions.

This is a finite sparse CPU counterexample for the FP16-backed INT4 path.
It makes no prediction about other build flags, other launches, integer MMA,
BF16 stores, a deployed binary or hardware parity.
