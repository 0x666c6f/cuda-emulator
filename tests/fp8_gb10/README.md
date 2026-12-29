# Packed FP8 conversion words from a GB10

One NVIDIA GB10 (compute capability 12.1), 2026-12-29 UTC, nvcc
13.0.88, CUDA driver API and runtime both 13000. The single native
`sm_121a` kernel in [capture.cu](capture.cu) reads runtime data and
uses inline PTX. It has no emulator inputs other than the synthetic
operand packet. No PTX JIT image is required. The cubin disassembly
showed these instructions in the conversion kernel for each format.

| Operation | Native instruction prefix | Occurrences per format |
|---|---|---:|
| Direct FP32 pair | F2FP.SATFINITE.E4M3.F32 or F2FP.SATFINITE.E5M2.F32 | 1 |
| Packed FP16 | F2FP.SATFINITE.E4M3.F16 or F2FP.SATFINITE.E5M2.F16 | 2 |
| Expand | F2FP.F16.E4M3 or F2FP.F16.E5M2 | 1 |

The extra FP16 narrowing follows a shared F2FP.F16.F32 conversion for
the double-rounding control. The direct instructions read the original
two registers. The device packet and the portable CPU probe were each
produced once. The result below compares complete words in order.

| Format | Operation | Packed results | Bit mismatches | NaN elements | NaN class mismatches | Reversed results differing |
|---|---|---:|---:|---:|---:|---:|
| E4M3 | FP32 pair | 4,446 | 0 | 20 | 0 | 4,444 |
| E5M2 | FP32 pair | 4,446 | 0 | 20 | 0 | 4,444 |
| E4M3 | FP16 pair | 131,072 | 0 | 4,092 | 0 | 131,072 |
| E5M2 | FP16 pair | 131,072 | 0 | 4,092 | 0 | 131,072 |
| E4M3 | Expand | 65,536 | 0 | 1,024 | 0 | 65,278 |
| E5M2 | Expand | 65,536 | 0 | 3,072 | 0 | 65,250 |

Each result has two elements. All 804,216 element classifications
agree. The measured NaN codes were 7f on narrowing and 7fff on
expansion. These words remain local expectations. Neither the device
sample nor the host convention promises NaN payloads, signs or exception
flags on other paths. There is no host versus device first difference.
This capture covers conversions only. It makes no claim about matrix
accumulation, performance, other devices or untested FP32 inputs.

## Inputs and controls

The generator unites both positive finite lattices, adjacent midpoints,
the two overflow transitions and the immediately neighboring FP32
words. It includes both signs, zeros, small and large subnormals, the
least normal, largest finite, infinity and quiet and signaling NaNs.
There are 1,108 magnitudes. Each sign uses both positions beside an
opposite-sign anchor. Seven extra asymmetric pairs in both orders
exercise simultaneous rounding and specials. Half inputs cover every
16-bit pattern in each position beside such an anchor. Expansion covers
all packed bytes. The two FP32 operands have high then low order. Packed
sources preserve order.

The test checks the reverse pair against the independently measured
word at the reversed input index. The first swap difference is index 0
for both narrowing paths (00c0 versus c000). Expansion at index 1 gives
00001800 versus 18000000 in E4M3 and 00000100 versus 01000000 in E5M2.

Rounding both inputs through FP16 on the GPU changed 508/4,446 E4M3
pairs and 496/4,446 E5M2 pairs. Examples use zero-based FP32 indices.

| Format | Index | FP32 high, low | Direct | Via half |
|---|---:|---|---|---|
| E4M3 | 246, first | 3a800001 c0000000 | 01c0 | 00c0 |
| E5M2 | 12, first | 37000001 c0000000 | 01c0 | 00c0 |
| E4M3 | 4432 | 3f880001 bf97ffff | 39b9 | 38ba |
| E5M2 | 4434 | 3f900001 bfafffff | 3dbd | 3cbe |
| E4M3 | 4442 | 7f800000 ff800000 | 7efe | 7efe |
| E5M2 | 4442 | 7f800000 ff800000 | 7bfb | 7bfb |

## Replay and provenance

The input begins with a little-endian uint32 FP32 pair count, followed
by pairs of uint32 in FP32, half and expansion order. The latter two put
their packed source in the first word and zero in the second. Output is
a pair of uint32 per input, E4M3 first, upper bits zero for narrowing.
The GPU appends the via-half controls in FP32 input order. The CPU
replay checks the direct results only against the host. The extra words
are compared against the device direct results.

[gb10.hex](gb10.hex) stores the entire device output. Concatenate the
eight byte planes in order, compress with zlib and encode in hex. The
test verifies the input and decoded output digests before comparison.

| Stream | Bytes | SHA-256 |
|---|---:|---|
| Input | 1,608,436 | `65374d51dbb1705b5614966311a7a8dc793c9cb8cb78f6788ba1156d5adc3b25` |
| Device including controls | 1,644,000 | `817cd6760088e8367df1968c5e08e689b993533b3c0e7f0c3679dafaeac5f4c9` |
| Host direct | 1,608,432 | `d64cf84f04266f0b1b3f78176cccc24ab8f2716044f13e43e79ae369c9ac2fce` |

For CPU replay, build target `fp8_gb10` and run CTest `fp8_gb10_words`.
No toolkit or device is needed. The capture is never built or launched
by CMake. For a separately authorized recapture use the source root,
a fresh private working directory OUT, a private TMPDIR and the matching
toolkit on PATH. Only the capture invocation requires the device. Run
that command under the site's exclusive GPU lock.

```sh
set -eu
umask 077
export CUDA_CACHE_DISABLE=1 PYTHONDONTWRITEBYTECODE=1
T=tests/fp8_gb10
python3 -IB "$T/check.py" inputs >"$OUT/inputs.bin"
nvcc -std=c++17 -O2 -gencode arch=compute_121a,code=sm_121a -o "$OUT/capture" "$T/capture.cu"
cuobjdump --dump-sass "$OUT/capture" >"$OUT/capture.sass"
grep -E 'arch =|Function :|F2FP' "$OUT/capture.sass"
(
  flock -x 9
  timeout 60s "$OUT/capture" <"$OUT/inputs.bin" >"$OUT/device.bin"
) 9<"${GPU_LOCK:?existing shared GPU lock}"
python3 -IB "$T/check.py" freeze <"$OUT/device.bin" >"$OUT/recapture.hex"
```

The freeze step refuses different raw results. Retain the original
binary for diagnosis if this happens. Compare decoded bytes since
different zlib versions may compress the same data differently.
