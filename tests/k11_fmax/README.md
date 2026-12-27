# K11 maximum with a signaling BF16 NaN

Compile the K11 wrapper with `-DSPARKPLUG_EMU_K11_FMAXF` and the standalone
[adapter](../../adapters/sparkplug/cuda_emu.h) first on its include path.
The adapter supplies `fmaxf` in the unnamed namespace reopened by
`k11_dsa.cu`. No global macro replaces the host function. Use the flag
only for the translation unit that needs it. Every unqualified maximum
in that namespace sees it, including branches this test does not execute.
Without the flag both host functions are unchanged. The binding is after
`common.cuh`, so its definitions keep their original lookup. K11 uses no
`fminf`. K13 and other translation units do not opt in.

Run on little-endian Linux with GNU C++17 and Python 3.9 or later.

```sh
python3 -IB tests/k11_fmax/check.py --mutate SPARKPLUG_GIT_REPOSITORY
python3 -IB tests/k11_fmax/check.py --sanitize SPARKPLUG_GIT_REPOSITORY
```

The check reads the unchanged `k11_emu.cpp` and five dependencies from
Sparkplug `daa208b9142bcdd594e85aae89a371ba24d63e94`, verifies the hashes
and preserves their relative paths in a temporary directory. There is no
sibling emulator header there. It calls `k11_emu_index` through the original
launcher and the adapter's own `emu::launch`. The [existing K11 cases](../k11_extend/README.md)
use quiet NaNs only. The new test shares their rational oracle.

* With 512 in lane 0, BF16 0x7f81 in lane 16 and 1 elsewhere, the Arm host
  maximum loses 512 in the first XOR step at line 73. The remaining 1 gives
  a scale of 1/256. Keeping 512 yields 2. Lines 250 and 213–216 compute
  the two scales. The test compares every stored byte and selection for
  both signs of all BF16 NaNs, two magnitude ties and one all-NaN warp.
* 209,376 scalar pairs cover all BF16 encodings and binary32 edge cases.
  The oracle classifies NaNs before decoding finite numbers. The probe
  checks lookup with and without the flag. Fast-math and finite-only
  builds of the opted-in wrapper are refused.
* `--mutate` makes two temporary adapter faults. Propagating a signaling
  NaN must reproduce the wrong KV bytes for both signs while quiet NaNs
  still pass. Always taking the first zero must give −0 for (−0, +0).

The expected device scale is inferred. The [CUDA Math API](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__SINGLE.html)
selects the numeric input for one NaN. The [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/mathematical-functions.html)
describes signaling encodings as quiet on device. Opposite zeros follow
[PTX max](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-max).
For two NaNs, `emu::kNan` is a local convention. No GPU payload, exception
flags, other launch paths or device parity are tested.

## Paired AArch64 control

On little-endian AArch64 Linux with GNU C++17, run from an emulator checkout
that contains commit `bac1434c8eec47b7cac1f8bb6c4e99e90c07b7d9` (#107).

```sh
timeout 60s python3 -IB tests/k11_fmax/paired.py SPARKPLUG_GIT_REPOSITORY
```

Use `--emulator PATH` to read #107 from a separate local Git repository.
The test compiles the original wrapper against #107 and the current adapter
with the same compiler and checks that the two unflagged objects are byte
identical. Only the third wrapper gets `-DSPARKPLUG_EMU_K11_FMAXF`. Both
executables link the same unflagged driver, runtime and core objects.
The driver's own scalar maximum must still return a NaN for the
signaling input paired with 512 in both executables.

The control requires the observed Arm failure on exactly 126 signaling
inputs (scale 1/256) and scale 2 on all 257 inputs with the flag. It checks
all stored bytes and selections, including both signs, 128 quiet NaNs, two
finite ties and a whole NaN warp. A different host result fails this
specific regression control. This is a CPU observation only.
