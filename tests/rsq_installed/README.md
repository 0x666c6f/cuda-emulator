# Installed GB10 reciprocal square-root replay

Each little-endian fixture row contains an FP32 input word and its
raw GB10 result for `rsqrt.approx.ftz.f32`. The 196,608 inputs cover both signs,
every exponent field, boundaries and midpoints of the mantissa segments,
signed zeros, subnormals, infinities, and selected NaN payloads.

For each of two header orders, the consumer calls the installed
`emu::rsqrt_approx_ftz` helper and executes an actual inline PTX statement
lowered by the candidate translator. The driver checks that the compiler
used the installed headers and that the translator chose the measured RSQ
route. It compares all outputs by integer bits. The fault arm flips the
translated result's sign for input negative zero and requires exactly one
mismatch in that route.

From the repository root on little-endian Linux with GCC, CMake, Python 3
and ripgrep, run both installed configurations in a fresh output directory.

```sh
bash tests/rsq_installed/run.sh "$PWD" /path/to/new-results
```

The focused captured words are included. To extract them again, pass the
retained full GB10 capture to `python3 -IB tests/rsq_installed/extract.py "$capture" /path/to/rsq.bin`.
Extraction verifies the full capture digest and prints the digest of the subset.

CTest runs the nominal replay with the package of the build, by [installed_replay.py](../installed_replay.py).
