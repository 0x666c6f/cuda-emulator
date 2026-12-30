# Installed replay for the #194 GB10 capture

Run on a little-endian Linux CPU with CMake, Make, a C++ compiler, Python 3
and ripgrep. Use a cuda-emulator checkout containing #194 and a fresh output directory. The script builds and installs separate Debug and Release packages.
It checks that the consumer resolves headers and libraries from each install.

```sh
bash run.sh /path/to/cuda-emulator /path/to/new-output
```

The compressed fixture contains the original output from GB10 job 32.
The kept generator supplies all 131,072 inputs and reproduces the retained
input hash. The checker compares six raw outputs per row with that capture
and with the byte-oriented reference. Bit casts preserve both zero signs
and saturation returns positive zero for both FP32 zero inputs.

The negative control reverses the halves in the join in a disposable copy
of each installed header. It must change all 131,071 asymmetric joins.
The five other fields and the one symmetric join must still match. The
script also runs the nominal checker on the mutated binary and requires
the precise mismatch count.

This is CPU replay against a retained device capture. It requires no GPU.
