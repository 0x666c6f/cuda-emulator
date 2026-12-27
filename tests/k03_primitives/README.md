# `__int_as_float` and `__trap`

The two names that `k03_batch.cu` and `k04_fp8.cu` of Sparkplug lack without the switches `SPARKPLUG_EMU_INT_AS_FLOAT`
and `SPARKPLUG_EMU_TRAP`. Run from the repository root on Linux with GNU C++17, Python 3.12 and a fresh build directory.

```sh
python3 -IB tests/k03_primitives/falsify.py
cmake -S . -B build-k03 -DCMAKE_BUILD_TYPE=Release
cmake --build build-k03 --target k03_primitives --parallel 1
ctest --test-dir build-k03 -R '^(int_as_float|reject_trap_(kernel|host))$' --output-on-failure --no-tests=error
```

| Check | Expected |
| --- | --- |
| 9 integers | The FP32 value of their bits, with the bias of 1.5 * 2^23 that `k03_batch.cu` uses and both ends of its range |
| 10 words | The same word back: zeros, a negative subnormal, infinities, quiet and signaling NaNs |
| Trap in thread 39 of block 1, and outside a launch | SIGABRT, the message and that thread |
| 5 faulty casts, 3 faulty traps | Each fails at the value or with the output that `falsify.py` predicts |
| Switches | A caller's own definition compiles unless that name's switch is on |

## The K03 slice

```sh
python3 -IB tests/k03_primitives/slice.py SPARKPLUG_GIT_REPOSITORY
```

It takes `k03_linear.cu`, `k03_batch.cu` and `k04_fp8.cu` unchanged from Sparkplug `daa208b9`, compiles each as a source
file of its own, and links them with the adapter and nothing else. No name is missing. Four calls through
`spk_k_linear_decode` and `spk_k_linear_prefill` then show what the linked kernels do:

| Call | Result |
| --- | --- |
| 9 rows, MXFP8 128 x 256 | Runs. All 1,152 FP32 sums equal those of the nine rows alone |
| 9 rows, INT4 128 x 256, the FP16 path | The same |
| 9 rows, INT4 128 x 512, the integer path | Stops at inline PTX, before it reaches `__int_as_float` |
| 1 row, MXFP8 1024 x 64 with `SPK_LINEAR_FP8` | Stops at `__trap`, in the conversion to E4M3 |

The integer path needs its L2 prefetch and its `m16n8k32` s8 `mma`, the FP8 path the E4M3 conversion and the MXFP8 `mma`.
Both kernels have them as inline PTX, which the emulator does not read. The weights and activations are synthetic, and
equal rows here show nothing about a GPU.
