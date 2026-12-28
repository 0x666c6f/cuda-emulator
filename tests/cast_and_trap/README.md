# `__int_as_float` and `__trap`

The two names behind the switches `CUDA_EMU_INT_AS_FLOAT` and `CUDA_EMU_TRAP`. Run from the repository root on Linux with GNU C++17, Python 3.12 and a fresh build directory.

```sh
python3 -IB tests/cast_and_trap/falsify.py
cmake -S . -B build-cast -DCMAKE_BUILD_TYPE=Release
cmake --build build-cast --target cast_and_trap --parallel 1
ctest --test-dir build-cast -R '^(int_as_float|reject_trap_(kernel|host))$' --output-on-failure --no-tests=error
```

| Check | Expected |
| --- | --- |
| 9 integers | The FP32 value of their bits, with the bias of 1.5 * 2^23 that turns an integer sum into a float, and both ends of its range |
| 10 words | The same word back: zeros, a negative subnormal, infinities, quiet and signaling NaNs |
| Trap in thread 39 of block 1, and outside a launch | SIGABRT, the message and that thread |
| 5 faulty casts, 3 faulty traps | Each fails at the value or with the output that `falsify.py` predicts |
| Switches | A caller's own definition compiles unless that name's switch is on |
