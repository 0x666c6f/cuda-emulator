# Standalone installed vector dot-product replay

The six signed and unsigned vector overloads of `__dp4a`, `__dp2a_lo`,
and `__dp2a_hi` are checked against 1,924,584 raw output words from GB10
job 343. The checker regenerates all 320,764 inputs and uses an independent
integer reference. It authenticates the regenerated inputs and the retained
capture.

## Verify an installed package

Use little-endian Linux, a C++17 compiler, CMake, Make, Python 3.10 or
later, and ripgrep. The installed cuda-emulator package must expose the
vector overloads merged in #235. No cuda-emulator checkout, CUDA toolkit,
GPU, or external fixture files are needed when using an existing install.

```sh
bash replay-installed.sh /path/to/install Debug /path/to/new-results
```

Pass `Release` for a Release install. The runner checks actual installed
header and library paths. It builds three private copies of the package
with injected header faults, verifies that the nominal CTest rejects each
one, and then checks precisely which overloads and outputs changed.

| Fault | Words changed |
| --- | ---: |
| Signed dispatch redirected to unsigned | 236,958 |
| High half redirected to low half | 181,082 |
| Upper byte lanes exchanged | 362,276 |

The fault injector expects the current implementation's header expressions.
A future refactor that changes those expressions will require adapting the
injection sites. Nominal replay uses the public vector overloads directly.

To build and test both fresh emulator package configurations from a source
checkout, run `bash run.sh /path/to/cuda-emulator /path/to/new-results`.

CTest runs the nominal replay with the package of the build, by [installed_replay.py](../installed_replay.py).
