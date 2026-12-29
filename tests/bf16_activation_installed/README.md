# Installed BF16 activation replay

The standalone consumer checks 193,354 EX2 and 193,354 RCP result words
against retained GB10 instruction data. An independent exact CPU reference
checks BF16 output words for 11 clamp settings at two store offsets, plus
the special-value probe and guards. The final-store control substitutes
truncation for round-to-nearest-even and must change 3,806 BF16 words at
each offset. The full activation runs on the CPU emulator.

## Replay

On little-endian Linux, with CMake, GCC, Python 3.9 or later and installed
cuda-emulator packages, pass a fresh consumer build path for each run.

```sh
bash replay-installed.sh /path/to/debug-install Debug ./consumer-debug
bash replay-installed.sh /path/to/release-install Release ./consumer-release
```

The consumer builds against the selected installed package with contraction
disabled and checks its actual include dependencies and simulator link path.
The root CTest suite also stages a fresh install for this replay when
configured with `-DCUDA_EMULATOR_FIXTURES=ON`. To build
each install separately, configure with `-DCMAKE_BUILD_TYPE=Debug` or `Release` and
`-DBUILD_TESTING=OFF`, build, and use `cmake --install BUILD --prefix PREFIX`.

## Capture provenance

The bundled XZ file decompresses to little-endian triples of opcode
(0 for EX2, 1 for RCP), FP32 input bits and captured FP32 result bits, in
capture order. The verifier checks the trace digest and size, every opcode,
input, result and repeated lookup count. It accepts either order of evaluating
the two lane expressions. Extraction took the result words directly
from the retained GB10 capture lookup. The archive is self-contained and
needs no GPU or external capture to run. The original 2,315,280,384-byte
capture has SHA-256
`2dd79f2b1ff7bda94cc5f79cca5db56739cac79b8a8ad6f6b94569ed00ba68bd`.

The optional provenance route compiles `fixture/launch.cpp` with
`ACTIVATION_EXTRACT` against an installed package that contains the
historical `approx_capture.h`. Run
`python3 -IB fixture/check.py EXTRACTOR --extract FULL_CAPTURE TRACE`
with a new destination. The same oracle and controls are checked during
extraction.
