# COV3 probe 11 reduction checks

The unchanged probe and the expanded sweep compile with CUDA 13.5.79 and
the isolated emulator candidate. The public overload accepts a const group
reference and forwards the value and callable. Its return type follows
`decltype(op(value, value))`. The expanded sweep instantiates all six built-in
operators with signed and unsigned 32- and 64-bit inputs, plus sum, minimum
and maximum with FP32 and FP64. Each instantiation also checks the return
type with an lvalue or rvalue operand and callable. The separate type matrix
checks rejected calls and reference-return diagnostics. CUDA can accept
some dangling reference forms with a warning. The CPU draft rejects their
execution explicitly.

| Earlier GB10 vectors | Added by the new capture |
| --- | --- |
| Unsigned 32-bit sum, min, max and all three bitwise ops in all supported tile widths and 64 coalesced masks | Direct signed 32-bit sum and bitwise tests, including overflow and negative values. Signed min and max already have vectors. |
| Unsigned 64-bit sum | Unsigned 64-bit min, max and bitwise ops and all six signed 64-bit operators |
| FP32 sum, min and max in all widths and the retained masks, including NaNs and signed zeros | New sign and payload positions across the permuted masks and all group cardinalities |
| FP64 sum, min and custom max over all 576 ordered pairs in tile-2 and two sparse lanes | Built-in FP64 max, wider tiles and the rest of the sparse size and placement matrix |

The new sweep uses tile widths 1, 2, 4, 8, 16 and 32 and every coalesced
cardinality from 1 through 32. Each participant writes all 30 operator results.
The independent CPU oracle checks 86,400 participant fields and 59,520
inactive fields in each schedule, including mixed signed zeros and a quiet
NaN with a known sign and payload. The earlier capture provides signaling
NaNs and FP64 two-NaN combinations. A signed-zero bit flip exercises the
new checker. Direct device vectors for narrower integers and calls using
FP16/BF16 or custom aggregate values remain outside this matrix.

## GB10 results

Spark A ran all 152 blocks in one non-exclusive dev job (357), with
CUDA 13.5.79. All 145,920 fields matched the CPU oracle and raw replay
in Debug and Release under ascending, descending and seeded:17.
There were zero mismatches. Flipping the sign of the captured FP64
negative zero at block 0, lane 0, field 27 was detected in every replay.

Capture SHA-256 `b174594df68d3461ad66f160d1aaaeaf421a3533feaef1ff35f78466523abc97`.

## Reproduce

Configure and run as described in `SCAN.md`, which includes
`cg_reduce_probe11_replay` in the build and CTest commands. The replay validates the capture digest, checks GPU
and CPU values against the independent oracle, then compares the raw
files. The two earlier captures replay unchanged.

The CUDA build uses the installed toolkit headers without the emulator
include paths. The executable emits binary little-endian records in
block and physical lane order. Its expected output is 1,167,360 bytes.

```bash
n=tests/cooperative_groups/collectives
"$CACHE" nvcc -std=c++17 -arch=sm_121a -O3 -x cu -c "$n/reduce_probe11.cpp" -o "$build/cg_reduce_probe11-device.o"
nvcc -arch=sm_121a "$build/cg_reduce_probe11-device.o" -o "$build/cg_reduce_probe11_capture"
gpuq run --class dev --owner "Emu Cooperative Groups" --name cg-reduce-probe11-gb10 --max-minutes 20 -- \
  bash -ec 'set -C; "$1" > "$2"' capture "$PWD/$build/cg_reduce_probe11_capture" "$PWD/$build/reduce-probe11-fresh.bin"
```
