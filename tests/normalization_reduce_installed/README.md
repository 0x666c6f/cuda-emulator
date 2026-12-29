# Installed normalization sum-of-squares replay

The acceptance subset takes rows 0, 1 and 4095 at each width and all 18
contraction witnesses from the original 4,096-row CPU trace. It exercises
widths 256, 512, 1024 and 2048 with one input slot, unit BF16 weights and
separate and fused accumulation. The trace is CPU evidence from the
`k_expert_reduce` translation of Sparkplug f613504b. The retained
per-lane traces were originally recorded on cuda-emulator efc78d82.

The exact oracle rounds rational products and sums with ties to even.
It uses exact squared midpoints for the FP32 square root and compares the
FP32 reciprocal and BF16 words. `freeze.py` matches all original retained
per-lane sums, block sums, root arguments, roots, reciprocals and BF16
words for the selected rows. The new warp partials are exact oracle
expectations. Each little-endian fixture binary stores 268 FP32 words per
row followed by all BF16 rows.

The control sums the same eight warp partials in reverse order. The
comparator rejects 32 changed block sums, including 16 traces whose BF16
output agrees. Each clean build checks 15,360 lane sums, 480 warp
partials and 75,264 BF16 words. CMake registers the installed replay
when `CUDA_EMULATOR_FIXTURES=ON`.

Use a little-endian Linux CPU with CMake, GCC, GNU Make, Python 3 and ripgrep.
For each emulator package, use a fresh consumer directory.

```sh
bash run.sh /path/to/debug-install Debug ./consumer-debug
bash run.sh /path/to/release-install Release ./consumer-release
```

With the original CPU trace directory available, regenerate the expectations
with `python3 -EB freeze.py /path/to/original-traces`.
