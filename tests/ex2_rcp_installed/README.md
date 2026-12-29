# Installed EX2 and RCP GB10 replay

This CPU consumer calls the installed helpers for `ex2.approx.ftz.f32` and
`rcp.approx.ftz.f32` and checks each result bit for bit against the retained
GB10 capture. It compares all 8,388,608 mantissas in each of eight positive
exponent bins. All other bins, including the negative bins, contribute 384
segment boundaries and interior points each. The two routes each check
67,302,400 words, including signed zeros, subnormals, infinities, and selected
NaN payloads.

The control flips the sign of the installed RCP result for negative zero.
The nominal comparator must reject it with exactly one RCP mismatch and
zero EX2 mismatches.

Run on Linux with CMake, GCC, GNU Make, grep, sha256sum and an installed
cuda-emulator package. Pass the original 2,315,280,384-byte retained capture
from `tests/approx_ftz/capture.cu` in the EX2, RCP, RSQ column format.
The runner authenticates the capture, checks the compiler and linker used
the requested install, and runs both comparisons after relocating the
installed consumer executable. The capture is external to this fixture,
so this is a standalone check with an explicit capture path.

```sh
bash run.sh /path/to/debug-install /path/to/results.bin Debug ./consumer-debug
bash run.sh /path/to/release-install /path/to/results.bin Release ./consumer-release
```
