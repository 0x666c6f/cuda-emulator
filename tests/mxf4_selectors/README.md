# MXFP4 rounding and scale selection

These tests use synthetic register words and a full warp. Build the
`mxf4_selectors` and `mxf4_context` targets and run CTest with
`-R '^mxf4_'`. The tests never load a CUDA driver.

* `check.py` constructs row-major operands independently of the CUTLASS
  strides in the emulator. Each of the 32 selector combinations has
  112 inputs for each legacy mode and for the separate grouped call. Every comparison includes all 128 output words.
  The marker uses K=0 and K=63. Changing one selected scale must change
  exactly its row or column. Padding bytes cannot contribute.
* `boundary.py` represents each exact product as an integer times
  2^-256. The two FP64 additions and the separate FP32 product and
  addition are rounded using integer remainders. The 24 finite cases
  include subnormals, cancellation, both halves, negative results,
  selected and ignored NaN scales and the largest finite result.
  The optional overflow profile is outside the finite contract.
* `grouped.py` checks all 65,536 pairs of raw scale bytes in each half
  of K over 512 tiles. Each half uses a different permutation of the
  scale table. At each selector extreme it checks 32 boundary cases
  and 20 probes of group boundaries, zero halves, truncation and the
  lower limit of the alignment grid. The reference forms products in
  units of 2^-256, sums groups on this lattice and discards low bits
  of each magnitude before the final addition. Three additional warps
  replay raw GB10 words from `grouped_gb10.txt`. All 79,232 results are
  compared as words, including NaNs and zeros.
* `rounding.py` checks all three sums on twelve more inputs. The oracle uses
  multiples of 2^-96 for this smaller exponent range. Only zero and
  normal finite FP32 results are admitted. It checks every word
  against each candidate before combining the results.
* The context tests distinguish missing lanes, different instructions,
  conflicting modes and a unanimous invalid mode. A call outside a
  running lane must stop before copying any operands. The refusal
  probes use isolated processes and check both the diagnostic and
  the saved operand and lane state.

## Reading the signatures

The low and high selector tuples are (0,0,0,0) and (2,1,2,3). Each
uses two possible A scale orders. The direct order takes the lower
supplier lane for rows 0 through 7. The swapped order exchanges the
two suppliers within each group. Each order has fourteen numerical
predictions. Only `direct.halves` and `direct.serial` describe the two
legacy modes. The separate `emu::mma_mxf4_grouped` call must match
`direct.grouped` even with the legacy mode set to 2. The same value
still stops a legacy call. Mixing the two operations in a warp or
changing just one lane's grouped selector must stop before any results
are written. These checks are independent of any device capture.

Let H and K be the exact dot products for the first and second 32
elements. RN rounds to FP32 with ties to even. RZ rounds toward zero.

| Label | Prediction |
|---|---|
| grouped | Sum four groups of 16, align the sums and C as described below, add, then RZ |
| serial | Start with C and add each product in order using RN |
| halves | Add H and K in FP64, add C in FP64, then RN |
| single | RN of the exact sum |
| stepZ | Like serial with RZ |
| exactZ | RZ of the exact sum |
| ceil | Round the exact sum toward positive infinity |
| hstep | RN of RN(C + H) + K |
| hmix | Add C to RN(H + K) in FP64, then RN |
| cut25 | Truncate each term to multiples of 2^(T−25), add, then RZ |
| cut26 | Use 2^(T−26) instead |
| endRN | Like cut25 with RN at the end |
| normT | Like cut25 with normalized nonzero products |
| zeroT | Like cut25 including zero products in the exponent search |

For cut25 and its variants, T is the largest exponent of nonzero C and nonzero products before
product normalization. Each operand contributes its unbiased exponent,
using zero for the E2M1 subnormal exponent, plus its scale exponent.
The normT alternative uses the exponent after multiplying.

For grouped, include SA + SB − 254 for each half with a nonzero product.
Two nonzero operands at different K positions can leave every product
zero. Conversely, products that cancel within or across groups still
count. Include the exponent of nonzero C, taking −126 for subnormal C. Use the
maximum of these exponents minus 35, with a lower limit of −174, as the
exponent of the alignment unit. Truncate each group and C toward zero
to multiples of that unit.

The original thirteen rules per order remain a separate control.
The split and edge frames together distinguish all 325 pairs of these labels
for a constant rule. Switching rules between those two frames can hide
42 out of 156 ordered changes at fixed scale order. Each joint frame
combines rows from both frames and alternates the B columns. On 64
inherited coordinates alone it distinguishes all 26 labels. The full
frames differ by at least eight words. Pairing the two joint frames
detects all 650 distinct label changes per selector, including 156
changes per fixed order. The classifier still requires both selectors,
dense and marker controls and every input byte before it reports a match.
A match only identifies a prediction on this finite sample.

## GB10 results

On the twelve frames below the grouped rule with direct scale order
matched all 1,536 D words. Swapping suppliers changed 432. The direct
cut25 rule missed 272 and direct exactZ missed 16. The test checks that
the complete capture distinguishes all 28 labels. It pins the input
digest and the digest of D in capture order, excluding input echoes.
The SHA-256 of the full capture is
`713195259901a88175f979591733fa316bfe9fd9fdc669144a27030e3d374aa3`.

Three further captures each contain 262,144 GB10 words. The first
includes 11,236 NaN words of 0x7fffffff. On the second, counting a
half with no nonzero products changed 4,467 words. On the third,
which tested predictions frozen after that correction, the old rule
missed 38,496 words. The corrected rule matched all three bit for bit.

`grouped_gb10.txt` stores three selector-zero warps in capture order.
Frame 192 of the second capture contrasts zero products with cancellation.
Frames 64 and 160 of the third cover disjoint masks and cancellation
within and across groups. Frame numbers start at zero. Each line holds
one lane in hex, ordered A0–3, B0–1, SA, SB, C0–3, D0–3.

## Manual capture on GB10

Use a private build directory and temporary directory. The example
uses a host with gpuq installed. The manual program takes one initialized
warp per frame, records the complete input, echoes the selected
operation and stores all output words. Compare the output after
the job completes.

```sh
set -eu
export CUDA_CACHE_DISABLE=1
T=tests/mxf4_selectors
python3 -IB "$T/device.py" --inputs > "$OUT/frames"
nvcc -std=c++17 -O2 -gencode arch=compute_121a,code=sm_121a -o "$OUT/capture" "$T/capture.cu"
cuobjdump --dump-sass "$OUT/capture" | grep OMMA
gpuq run --class gate --owner "${OWNER:?}" --name mxf4-selectors -- sh -c '"$1/capture" < "$1/frames" > "$1/results"' sh "$OUT"
python3 -IB "$T/device.py" --inspect "$OUT/results"
```

The input is 18,480 bytes. The capture is 24,672 bytes and contains
1,536 D words. An unknown, mixed, incomplete or conflicting result
is an error. For each numerical label the inspector gives its total
mismatch count and first differing word in lane order. The left word
is the prediction and the right word the capture.
