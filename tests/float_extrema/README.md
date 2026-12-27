# A signaling NaN must not hide a numeric neighbor

Run on little-endian Linux with GNU C++17 and Python 3.9 or later.

```sh
python3 -IB tests/float_extrema/check.py SPARKPLUG_GIT_REPOSITORY
python3 -IB tests/float_extrema/check.py --sanitize SPARKPLUG_GIT_REPOSITORY
```

The [CUDA Math API](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html)
selects the numeric argument of `fmaxf` and `fminf` when exactly one input is NaN.
The [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html)
describes the quiet handling of signaling encodings. For opposite zeros the adapter
follows [PTX min and max](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-min),
where −0 precedes +0. For two NaNs, returning `emu::kNan` is an emulator convention.
There is no claim about a device payload or exception flags.

The opt-in [adapter](../../adapters/sparkplug/float_extrema.h) compares binary32
encodings. Only the K11 extend probe imports `fmaxf` in the kernel's unnamed
namespace. It leaves the host library, common header, other translation units,
core and build settings alone.

## Reproducer

Sparkplug `daa208b9142bcdd594e85aae89a371ba24d63e94`, unchanged `k11_dsa.cu`.
Lane 0 has BF16 512, lane 16 has 0x7f81, all others have 1. On the original
Arm build the first XOR step at line 73 loses 512. The stored scale is then
1/256 instead of 2. Quiet 0x7fc0 already gives 2.

* The test runs the real `SPK_DSA_EXTEND` launcher on both signs of every BF16
  NaN, two finite magnitude ties and a whole NaN warp. It reverses the lane
  order for values, with −512 as the numeric partner. The rational oracle
  from [k11_extend](../k11_extend/check.py) checks complete KV and selection
  bytes, including scales. The last case exercises lines 213–214 after a
  warp returns NaN. The other warps still supply the maximum.
* The scalar test compiles the pinned expressions at `k11_dsa.cu:213` and
  `k13_screen.cu:507` in isolation. Each gets 209,376 ordered pairs, including
  all BF16 encodings, equal inputs, signed zeros, infinities, subnormals and
  FP32-only NaN payloads. The oracle classifies NaNs before decoding numbers.
  K13 supplies a minimum expression only. Its adapter and launches are unchanged.

The six source hashes are checked before compiling. The adapter requires IEEE
binary32. The test verifies rejection of fast-math and finite-only builds.
The expected scale on a device is inferred from the source and the rules above.
These are synthetic CPU tests only.
Other kernels, device execution and production parity are outside this check.
