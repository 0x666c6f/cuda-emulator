# Gate 247 common-sum replay from an installed package

The fixture verifies the merged common-sum correction from #230 using the
retained raw GB10 words in `fixture/gate247.xz`. Each replay checks the
original capture digest and regenerates the exact input stream, checking its
digest before comparing results.

The scalar executable calls the common sum directly. The warp executable
calls the existing scaled E4M3 and BF16 wrappers. Each path checks
2,097,152 words per form, including the sign of zero and every subnormal.
The E4M3 capture contains 302,215 positive zeros and 597,992 nonzero
subnormals. The BF16 capture contains 98,727 positive zeros and 480,189
nonzero subnormals. Neither contains a negative-zero result.

## Verify from the repository root

Use little-endian Linux, a C++17 compiler, CMake, Make, Python 3 and ripgrep.
The public emulator package must contain the common-sum correction. The
nominal replay needs neither a CUDA toolkit nor a GPU nor a source checkout.

```sh
bash tests/mxf8_underflow_installed/replay-installed.sh /path/to/emulator-prefix Debug /path/to/new-results
```

Pass `Release` for a Release install. To build both clean packages and the
private fault packages, run

```sh
bash tests/mxf8_underflow_installed/run.sh "$PWD" /path/to/new-results
```

Keep the output directory outside the source tree. The fault build needs
the source checkout so the scalar header and the warp library both use the
same modified code. It lowers the underflow grid from 2^-158 to 2^-159.
The expected differences per path are 1,144 E4M3 words and 1,152 BF16 words.
A future refactor of the grid constant may require updating the injection
site. The fixture uses no inline PTX lowering.

CTest runs the nominal replay with the package of the build, by [installed_replay.py](../installed_replay.py).
