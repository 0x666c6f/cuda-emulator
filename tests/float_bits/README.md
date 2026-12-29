# Floating-point bit access and saturation

The signatures and results follow CUDA 13.5, `crt/device_functions.h`
and `crt/device_double_functions.h`. Define `CUDA_EMU_FLOAT_BITS` or
`CUDA_EMU_SATURATEF` before including `cuda_builtins.h`. The two switches
are independent of each other and of the existing inverse casts. Both
default to off. No changes to API 1.

* `__float_as_int` and `__double_as_longlong` return the bits as signed
  integers. A NaN keeps its sign, quiet bit and payload.
* `__double2hiint` and `__double2loint` return bits 63 through 32 and
  31 through 0 respectively. `__hiloint2double(hi, lo)` takes the high
  word first. A negative low word must leave the high word intact.
* `__saturatef` returns positive zero for either zero, any negative input
  or any NaN. Positive inputs below one keep their bits, including
  subnormals. Inputs at or above one, including positive infinity, give one.
  This covers the default mode with subnormals enabled.

The test generates 131,072 records. Every sign and exponent field occurs
with a zero fraction, the first and last mantissas and both sides of the
quiet bit. The double to split and the two integers to join come from
different inputs. A swap in both directions cannot cancel out. Python
reorders the original bytes for five outputs and compares numerical
values only for the clamp. It reports the first mismatch per function
and hashes the raw results in input order.

## CPU

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target float_bits
ctest --test-dir build -R '^float_bits$' --no-tests=error --output-on-failure
```

## Optional CUDA comparison

Use a machine with one visible GB10 and the CUDA 13.5 toolkit. The CUDA
build uses the toolkit functions directly. Run the capture through the
machine's GPU queue where required. Keep its input and output binary.

```sh
nvcc -std=c++17 -arch=sm_121a --ftz=false -O3 tests/float_bits/probe.cu -o probe
python3 -IB tests/float_bits/check.py --generate > inputs.bin
./probe < inputs.bin > device.bin
python3 -IB tests/float_bits/check.py --compare device.bin
build/float_bits < inputs.bin > cpu.bin
cmp cpu.bin device.bin
```

A successful CPU test alone gives no evidence about device execution. The
answers of a GB10 for these functions are in the [rounding test](../rounding/README.md).
