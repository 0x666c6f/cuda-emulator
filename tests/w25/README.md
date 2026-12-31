# W25 group accumulation

Include `w25.h` in a host translation and call the helper from every lane.
Start `total` at zero once per tile and K partition. Keep it across groups.

```cpp
float total[4] = {};
// For each group, after loading codes, scales and activation:
emu::w25::group<emu::w25::Rounding::fused>(total, codes, scales, activation);
```

Choose `Rounding::separate` for a rounded product followed by a rounded addition.
Both paths require round-to-nearest with ties to even and gradual underflow.
Neither changes the build flags, existing matrix operations or other expressions.

For lane `4*r + t` of a warp, the arrays contain the following.

* `uint32_t codes[2][4]` holds rows `r` and `r+8`, four consecutive words per row.
  One word describes 16 columns. In that word the code of column
  `8*u + 2*t + j` starts at bit `16*u + 2*t + 8*j`. The two-bit index selects
  an FP16 value from `be0b b73f 373f 3e0b`, in that order.
* `uint16_t scales[2]` holds the FP16 scale bits of those same two rows.
* `uint32_t activation[4][2]` supplies route `r`. Word `[k][u]` holds two FP16
  values starting at column `16*k + 8*u + 2*t`, earlier value in the low half.
  Supply zeros for an inactive route.
* `float total[4]` receives routes `2*t` and `2*t+1` for row `r`, then the same
  two routes for row `r+8`.

## Regression

Run `ctest --test-dir build -R '^w25_groups$' --output-on-failure`.
The Python reference uses row-major integer arithmetic. It aligns each MMA's
addends to the largest exponent minus 25 and truncates the result to 24 bits.
It keeps exact products of the FP16 scales and these partial sums in units of
2^-72. It rounds with integer quotient and remainder at the chosen steps.

One warp takes four groups for W1. Four warps take four groups each for W2,
then add the four partials in order. The test compares every intermediate
total and the final reduction, 10,752 FP32 words across both modes and two
scale sets. With fractional scales the two modes differ on 78 of 512 W1 words
and 422 of 2,176 W2 words. With the finite power-of-two controls every product
is exactly representable and all words agree.

## CPU comparison using host tanhf

A separate CPU experiment used Sparkplug `f613504b`, file `k06_experts.cu`,
both stages of `k_expert<X_W25, STAGE, 1>`, two synthetic experts, five input
rows, one slot per row, latent width 256, hidden width 1,024 and clamp 2.5.
Only the four scale updates were changed between the two reference builds.
Replacing the group loop with the helper in the respective modes reproduced
both references byte for byte. Counts below cover routed rows only.

| Synthetic seed | Active rows | Hidden FP16 words changed | Output FP32 words changed |
| --- | ---: | ---: | ---: |
| 48289 | 4 | 5 / 4,096 | 622 / 1,024 |
| 53174 | 5 | 2 / 5,120 | 612 / 1,280 |

For seed 48289, changing W1 alone moved 404 output words. Changing W2 alone
moved 423. Those effects overlap. The first changed hidden word, index 1283,
went from `10ac` to `10ad`. Output word zero went from `41e73d28` to `41e73d29`.

In a build of these templates for `sm_121a` with nvcc 13.0.88 and `-O3`,
forcing separate operations replaced four FFMA instructions per stage with
four FMUL and four FADD. Other FFMA instructions remain in W1. The group
test stops before activation.

## Captured GB10 comparison

Run `ctest --test-dir build -R '^w25_' --output-on-failure` for both tests.
The second test regenerates the synthetic inputs and calls the group helper
for both stages. It reproduces the observed activation sequence with FP32
division, the small-argument polynomial, EX2 and RCP, sign restoration and
saturation. It then applies the signed 64-element rotation, FP16 conversion,
second projection and route weights. The normalization stage is outside this
test. Using host tanhf in the fused replay missed 16 hidden words and 1,032
output words across the two seeds.

The following counts compare the separately rounded and fused **device**
outputs. Both modes agree word for word with their CPU replays. The default
device build matches the explicit fused build on both inputs.

| Seed | Hidden FP16 changes | Final FP32 changes |
| --- | ---: | ---: |
| 48289 | 3 / 4,096 | 468 / 1,024 |
| 53174 | 6 / 5,120 | 872 / 1,280 |

`replay.xz` contains little-endian data. First come 6,133 sorted uint32 triples
(operation, input, result) extracted from the complete GB10 flush-to-zero
instruction capture with SHA-256
`2dd79f2b1ff7bda94cc5f79cca5db56739cac79b8a8ad6f6b94569ed00ba68bd`.
Operation 0 is EX2 and 1 is RCP. Lookup fails on any unrecorded operand.
The remaining bytes are six device frames in seed order, each seed with
default, forced fused and forced separate scale updates in that order.
Each frame holds 5,120 FP16 hidden words followed by 1,280 FP32 outputs.
Only the first four rows of seed 48289 are routed. The test compares every
routed word directly and checks that the two rounding modes stay distinct.
This fixture supports these cases only. It does not provide a general CUDA
tanh implementation or imply identical behavior on another compiler or GPU.

See [the installed replay](INSTALLED.md) to run both checks with an installed package.
