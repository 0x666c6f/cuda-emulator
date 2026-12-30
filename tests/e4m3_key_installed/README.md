# Installed E4M3 tensor-key widening

This fixture tests the installed tensor-key helper
`emu::tensor_inputs::e4m3x2_to_f16x2` introduced in #197. It compares all
65,536 packed input pairs against the E4M3 expansion column of the
authenticated `tests/fp8_gb10/gb10.hex` capture and an independent FP16
bit calculation. The high half of the source register is deliberately
nonzero. Both E4M3 NaN codes must widen to FP16 word `7fff`.

The negative control preserves the sign of E4M3 code `ff`. It changes
512 lanes in exactly 511 packed words, including the pair with two
negative NaNs. The verifier checks the expected bit position of every
change. This is a conversion replay using retained GB10 words.

Run with a clean installed cuda-emulator package on Linux with CMake,
GCC, GNU Make, grep and Python 3. The consumer installs and then moves
the executable, verifier, and extracted capture together. The parent
CTest also moves the emulator package before building the consumer.

```sh
bash run.sh /path/to/debug-install Debug ./consumer-debug
bash run.sh /path/to/release-install Release ./consumer-release
```
