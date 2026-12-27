# The FP32 to E4M3 conversion of K04's FP8 path

`fp8::pack_e4m3` (`fp8.cuh:217`) is the first instruction at which Sparkplug's opt-in FP8 prefill stops here:
`cvt.rn.satfinite.e4m3x2.f32`. This test has it on the CPU, runs the kernel that uses it, and shows that the call then
stops at the block-scaled `mma`. The conversion is in this folder and not in `emu/`: the core and the adapter are as before.

```sh
python3 -IB tests/k04_e4m3/check.py [SPARKPLUG_GIT_REPOSITORY]
python3 -IB tests/k04_e4m3/closure.py SPARKPLUG_GIT_REPOSITORY
```

Both need Linux, GNU C++17 and Python 3.12. Without the repository, `check.py` checks the conversion alone. The kernels are those
of Sparkplug `daa208b9`, unchanged. Neither script is in CTest.

## Which instructions have a CPU meaning

By [PTX ISA 9.5](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html):

| Instruction | What the text settles | Here |
| --- | --- | --- |
| `cvt.rn.satfinite.e4m3x2.f32 d, a, b` | Nearest even, above 448 to 448 with the sign, subnormals kept, `b` in the low byte. A NaN gives a NaN. | Exact. A NaN stops: 0x7F and 0xFF are both NaNs, and the text does not choose. |
| `cp.async.cg.shared.global [d], [s], 16, n` | `n` bytes, then zeros | For `n` 0 and 16, the two that `k_fp8_gemm` has. Any other stops. Only there to reach the `mma`; its bytes are not checked. |
| `mma…mxf8f6f4.block_scale…f32.e4m3.e4m3.f32.ue8m0` | "The accumulation order, rounding, and handling of subnormal inputs are unspecified." | Stops |

## Checks

| Check | Expected |
| --- | --- |
| Every FP32 value but the NaNs, 2 x 2,139,095,041 | The code that exact fractions give |
| 254 x 254 pairs of codes | The first argument in the low byte |
| 6 NaNs in either place | SIGABRT and the message |
| `k_fp8_quant`, 13 rows of 64, 576 and 4096 columns, in 1, 5 and 13 blocks | Every byte of the operands, in the order `fp8.cuh` describes. Activations, guards unchanged. |
| A row with an infinity or a NaN | SIGABRT. The kernel multiplies it by 0 and converts the NaN; a device goes on and marks the row by its scale. |
| The seeded mutant: ties away from zero | The scan fails at 0x3A800000, 2^-10. In the kernel exactly the ties below which the code is even differ. |

`spk_linear_fp8` as a whole stops in each build, with its output untouched:

| Build | Operands | Stops at |
| --- | --- | --- |
| Unchanged | Incomplete | The conversion |
| With the conversion | Complete | `cp.async` with a byte count |
| With both | Complete | The `mma`: `__trap` in its place, or its PTX with `__CUDA_ARCH_SPECIFIC__` |

## What K03 and K04 still reach

`closure.py` lists the inline PTX that each kernel can reach under the adapter, and fails if a list changes.

| Site | Instruction | Kernels |
| --- | --- | --- |
| `k03_batch.cu:117`, `k03_linear.cu:426` | `prefetch.global.L2` | `k_linear_u4_batch`, `k_linear_u4_rows` |
| `k03_batch.cu:51` | `mma` m16n8k32 s8 s8, s32 | `k_linear_u4_batch` |
| `k03_linear.cu:355` | `mma` m16n8k32 u8 s8, s32 | `k_linear_u4_rows` |
| `k03_linear.cu:168` | `mma` m16n8k64 u4 s4, s32 | `k_linear_u4` |
| `k03_linear.cu:613`, `619` | `mma` m16n8k16 BF16, FP32 | `k_linear_gemm`, `k_linear_gate_bf16` |
| `k03_linear.cu:688` | `add.rn.bf16x2` | `k_linear_gemm` |
| `common.cuh:83`, `84`, `102` | `ex2.approx`, `rcp.approx`, `cvt.rn.bf16x2.f32` | `k_linear_gemm`, `k_fp8_gemm` |
| `common.cuh:165` | `cp.async` with a byte count | `k_fp8_gemm` |
| `fp8.cuh:190`, `204` | `mma` MXFP8 | `k_fp8_gemm` |
| `fp8.cuh:220` | `cvt.rn.satfinite.e4m3x2.f32` | `k_fp8_quant` |
| `spk_l2hint.cuh:26`, `44`, `49` | `createpolicy`, `ld.global.nc` with a hint | The K03 kernels. Sparkplug's default; the other K03 tests here turn it off. |

The activations and weights are synthetic. Nothing here shows what a GPU computes, or covers a production route.
