# Supported CUDA

These are the names of API 1. [tests/api.cpp](../tests/api.cpp) holds each to its type, and does not compile when one is
gone. All other names in the headers are internal: they can change without a new API number.

| Header | Names |
|---|---|
| `cuda_emu.h`, launch | `emu::run_grid`, `emu::shared_region`, `emu::weights`, `emu::stop` |
| `cuda_emu.h`, for PTX wrappers | `emu::copy_async`, `emu::copies_commit`, `emu::copies_wait`, `emu::ldmatrix_x4`, `emu::mma_fp16` |
| `cuda_emu.h`, device | `__fmul_rn`, `__fadd_rn`, `__fmaf_rn`, `__float2int_rn`, `__uint_as_float`, `__float_as_uint`, `__byte_perm`, `__popc`, `__ldg`, `__cvta_generic_to_shared`, `min`, `max` |
| `fdiv_rn.h`, included by `cuda_emu.h` | `emu::div_rn`, `__fdiv_rn` |
| `fsub_rn.h`, which `cuda_emu.h` does not include | `emu::sub_rn`, `__fsub_rn` |
| `cuda_builtins.h` | `threadIdx`, `blockIdx`, `gridDim`, `blockDim`, `__syncthreads`, `__syncwarp`, `__shfl_xor_sync`, `__shfl_up_sync`, `__ballot_sync` |
| `cuda_fp16.h` | `half`, `__float2half_rn`, `__half2float`, `__ushort_as_half`, `__half_as_ushort` |
| `cuda_runtime.h`, types | `uint2`, `uint3`, `uint4`, `float2`, `float4`, `dim3`, `make_uint2`, `make_float2` |
| `cuda_runtime.h`, qualifiers | `__host__`, `__device__`, `__forceinline__`, `__launch_bounds__`, `__global__`, `__shared__` |
| `cuda_runtime.h`, for launchers | `cudaStream_t`, `cudaEvent_t`, `cudaLaunchAttribute`, `cudaLaunchConfig_t`, `cudaLaunchAttributePriority`, `cudaLaunchAttributeProgrammaticStreamSerialization` |
| `mxf4_emu.h` | `p1::mma_mxf4_fragments`, `p1::emu_rounding` |
| `ptx_traps.h` | `asm`, `asm volatile` |
| `api.h` | `emu::require_build`, `CUDA_EMULATOR_API`, `CUDA_EMULATOR_ABI` |

`gridDim` and `blockDim` are macros. A file that also fills in a `cudaLaunchConfig_t` must do so before it includes
`cuda_builtins.h`.

## What they do

[FP32 division](INTEGRATION_FDIV_RN.md) rounds once to nearest even and preserves subnormals.

| Part | Supported | Limits |
|---|---|---|
| Launch | `emu::run_grid` with a grid, a block size, dynamic shared memory and a body | Blocks are whole warps of 32 threads in x, with y and z 1. At most 101,376 bytes of shared memory. |
| Blocks | One after the other | Blocks never overlap in time, so a kernel whose blocks wait for each other is not supported. |
| Threads | Fibers on one host thread. The warp order between barriers is drawn anew each time. | A wrong order can be found, but one run does not show that there is no race. For shared memory see the [race check](#opt-in-race-check-for-shared-memory). |
| Barriers | `__syncthreads`, `__syncwarp` | `__syncthreads()` stops when called outside a running lane, including from the host or a warp callback. Stops if only some of the threads reach it, or if threads of a block wait at different `__syncthreads`. Each one in the source counts as another barrier, also where a device would let them match. Different rounds of a loop at the same one are not told apart, nor are two `__syncwarp`. |
| Block vote | Opt-in `__syncthreads_or(int)` returns 1 for any nonzero predicate in the block and 0 otherwise. | Define `CUDA_EMU_ENABLE_SYNCTHREADS_OR` before `cuda_builtins.h`. Outside API 1. Same site and participation limits as block barriers. See [tests](../tests/syncthreads_or/README.md). |
| Warp | `__shfl_xor_sync`, `__shfl_up_sync`, `__ballot_sync` | All 32 lanes, 32-bit values, one offset for the warp. |
| Memory | Shared and global memory, `cp.async` with groups and waits, `__ldg` from the registered weights | Copy alignment and shared bounds are checked. Bounds of global memory are not. |
| Tensor | `ldmatrix` x4 b16, `mma` m16n8k16 for FP16, the MXFP4 `mma` with its operand layout | The FP16 one adds [as a GB10 does](#the-sum-inside-an-mma). For the opt-in signed byte instruction see [m16n8k32](../tests/mma_s8/README.md). |
| Numbers | FP32 multiply, add, subtract, fused multiply-add and round to integer; FP16 conversion | Set the host to round to nearest, ties to even, with gradual underflow. In particular, `__fmul_rn` and `__fadd_rn` use the [host rounding mode](../tests/host_rounding/probe.cpp). Build the caller with `-ffp-contract=off`. |
| Inline PTX | None. A kernel's wrappers call the functions above, and [ptx_traps.h](../emu/ptx_traps.h) makes `asm` stop the process. | The emulator does not read PTX. |

Only unsigned 32-bit add, OR, AND and maximum are supported among atomics. The emulator does not support textures, streams,
events or the CUDA runtime itself.

## Opt-in binary64 addition and multiplication

Define `CUDA_EMU_ENABLE_DOUBLE_RN` before including `cuda_builtins.h` for `__dadd_rn` and
`__dmul_rn` outside API 1. Each rounds once to nearest, ties to even. Finite operands only.
NaN or infinity inputs abort. See the [limits and checks](../tests/double_rn/README.md).

## Opt-in binary64 division

Define `CUDA_EMU_ENABLE_DDIV_RN` before including `cuda_builtins.h` for
`double __ddiv_rn(double, double)` outside API 1. This separate switch enables
nearest-even division with gradual underflow, signed zero and infinity.
NaN inputs, zero over zero and infinity over infinity produce a quiet NaN.
Its payload is local to the emulator. See the [division checks](../tests/ddiv_rn/README.md).

## Opt-in 32-bit unsigned atomic add

Define `CUDA_EMU_ATOMIC_ADD_U32` before including `cuda_builtins.h` for
`uint32_t atomicAdd(uint32_t*, uint32_t)`. This name is outside API 1. Leave it off for existing local shims.
A running fiber gets the old word and adds modulo 2³² without yielding. The instruction rejects null or
misaligned words, registered weights and writes into the unused part of the shared region. As with ordinary
global accesses, the caller must supply live, writable storage of sufficient size. Lane order is unspecified.
The host operation models neither device memory ordering nor concurrent blocks.

## Opt-in 32-bit unsigned atomic OR

Define `CUDA_EMU_ATOMIC_OR_U32` before including `cuda_builtins.h` for
`uint32_t atomicOr(uint32_t*, uint32_t)`. This separate opt-in is outside API 1.
A running fiber returns the previous word and stores its bitwise OR with the mask without yielding.
The pointer must refer to an aligned, writable global or launch-shared word. The same access limits
and ordering restrictions as for unsigned add apply. See the [OR tests](../tests/atomic_or/README.md).

## Opt-in 32-bit unsigned atomic AND

Define `CUDA_EMU_ATOMIC_AND_U32` before including `cuda_builtins.h` to enable
`uint32_t atomicAnd(uint32_t*, uint32_t)` outside API 1. A running fiber stores the bitwise AND
of the word and mask, returning the old word. The same access and ordering limits as for
unsigned add apply. See the [AND tests](../tests/atomic_and/README.md).

## Opt-in 32-bit unsigned atomic maximum

Define `CUDA_EMU_ATOMIC_MAX_U32` before including `cuda_builtins.h` for
`uint32_t atomicMax(uint32_t*, uint32_t)` outside API 1. A running fiber returns the old word
and stores the larger unsigned value. The access and ordering limits for unsigned add apply.
See the [maximum tests](../tests/atomic_max/README.md).

## Opt-in binary64 subtraction

Define `CUDA_EMU_ENABLE_DSUB_RN` before including `cuda_builtins.h` for `__dsub_rn` outside API 1.
The difference rounds once to nearest, ties to even. NaN inputs and same-sign infinity pairs stop
the process because the exact NaN bits are unspecified. See the [subtraction checks](../tests/dsub_rn/README.md).

## Opt-in unsigned vector constructor

Define `CUDA_EMU_MAKE_UINT4` before the first emulator include to enable
`make_uint4(x, y, z, w)` in `cuda_emu.h`. The four 32-bit unsigned words go into
the corresponding fields unchanged. The result has size and alignment 16.
Leave this switch off for translation units with their own constructor. It
is independent of the indexed shuffle switch and outside API 1.

## Opt-in bit casts and trap

Define the desired switches before including `cuda_builtins.h`. They are independent and outside API 1. Leave a switch off if the
caller has its own definition.

| Switch | Name | What it does |
|---|---|---|
| `CUDA_EMU_INT_AS_FLOAT` | `float __int_as_float(int)` | Returns the 32 bits unchanged, also those of a NaN, a subnormal or a negative zero. |
| `CUDA_EMU_LONGLONG_AS_DOUBLE` | `double __longlong_as_double(long long)` | Copies all 64 bits, including the sign and NaN payload. [CPU checks](../tests/longlong_as_double/verify.py) |
| `CUDA_EMU_TRAP` | `void __trap()` | Stops the process and names the thread. A device ends the kernel and reports an error to the host later. |

A kernel that ends the branch for an unsupported device in `__trap` compiles and links here, and stops when it runs. See the
[tests](../tests/cast_and_trap/README.md).

## Opt-in indexed shuffle

Define `CUDA_EMU_SHFL_SYNC` before the first include of any emulator header to enable `__shfl_sync` in
`cuda_emu.h`. Leave it undefined if the caller provides its own implementation. This opt-in name is outside API 1.

Each lane selects its own source lane (0–31) in the same warp. All 32 lanes must participate with the full mask
(`0xffffffff`) and width 32. The emulator aborts on any other mask or width or an out-of-range source. It does
not wrap the source. Only 32-bit values compile.

## Opt-in down shuffle

Define `CUDA_EMU_SHFL_DOWN_SYNC` before the first include of any emulator header to enable `__shfl_down_sync` in
`cuda_emu.h`. The switch is independent of the others, and the name is outside API 1.

Lane i receives the 32 bits of lane i + delta, or keeps its own where that is past lane 31. All 32 lanes must take part
with the full mask, width 32 and the same delta from 0 to 31; anything else stops. Only `int`, `unsigned` and `float`
compile. See the [tests](../tests/shfl_down_sync/README.md).

## The number of launches

`emu::launch_count()` in [cuda_emu.h](../emu/cuda_emu.h) returns how many grids the calling thread has started. A refused grid does not
count. A harness that logs launches through its own wrapper can compare the two numbers and find a launch that went past the wrapper.
Outside API 1. See the [test](../tests/launch_count/check.cpp).

## Opt-in race check for shared memory

In the emulator the lanes of a warp meet at every shuffle, ballot, `ldmatrix` and `mma`, and a lane runs on alone until the
next one. A kernel that relies on the first, or is hurt by the second, gets values that no document promises. CUDA orders
the memory accesses of a warp's lanes at `__syncwarp`, and those of a block at `__syncthreads` and its variants. Of
[shuffles and votes](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html) it says
that they order nothing, and of `mma` and `ldmatrix` only that they wait for the warp. A data race has no defined result.

The check is a library of its own. Link it in place of `cuda_emulator::cuda_emulator`. No kernel source changes:

```cmake
target_link_libraries(my_checked_program PRIVATE cuda_emulator::races)
```

CMake then compiles the target's files with `-fsanitize=thread`, `-fno-lto`, `-fno-builtin-memcpy`, `-fno-builtin-memmove`
and `-fno-builtin-memset`, and defines `CUDA_EMU_SHARED_RACES`. The program also gets its `memcpy`, `memmove` and `memset` from
the library. A program that links only `cuda_emulator::cuda_emulator` has no part of this and runs as before.

The process then stops at the second of two accesses to a byte of the launch's shared memory if two threads make them, at
least one is a store, not both are atomic, and neither a barrier of the block nor a `__syncwarp` of their common warp came
between them. Two stores of the same value are a race too. The message has both accesses. `addr2line -i -e PROGRAM CODE`
gives their lines if the file was compiled with `-g`.

The check adds no wait, changes no value and leaves the order of the lanes as it is. On the path that a run takes, whether
there is a race does not depend on the seed. Which pair of accesses is named first can.

| Checked | Not checked |
|---|---|
| Loads, stores and copies in the launch's dynamic shared memory | Global memory, and `__shared__` arrays with a size of their own |
| `memcpy`, `memmove` and `memset`, also of a fixed size | Other library functions, such as `memcmp`. `__builtin_memcpy` and its like by that name, inline assembly, and functions marked `no_sanitize` |
| The rows of `emu::ldmatrix_x4`, each as a load by the lane that gives its address | What another function given to `emu::warp_op` loads |
| `cp.async`, as a store where it is issued and one where the thread waits for it, in every build type | A load by another thread between the two. It finds the pattern, as without the check |
| The unsigned atomics above, which do not race among themselves | Fences and other atomics: a file with one does not link |

Accesses that the host compiler removes are not seen, nor are paths that the run does not take. So a run without a stop is no
proof that a kernel has no race, and a stop does not say what a device would compute.

A launch stops instead of running unchecked in these cases:

- One of the program's files includes the emulator's headers without these options.
- `-fsanitize=thread` was given to the linker too. The compiler's own runtime can end the program before the launch.
- The compiler does not report the accesses of a file, as when a later `-flto` wins over `-fno-lto`. Each file with the options and
  the emulator's headers makes a store of its own at program start, and the check did not see it.
- One of these stores was not made yet. They are made at constructor priority 101. So launch from `main`, or from a global object or
  a constructor of the program itself, with a higher priority number or none. Any earlier launch is refused, also one without a
  race. That includes a launch from a global object or constructor of a shared library that the program is linked with, because
  they run before the program's own. `main` can call into that library, or open it with `dlopen` instead.

Two kinds of kernel code are not looked for, and a race there can go unseen: code in a shared library, and code in a file that does
not include the emulator's headers. A file with the options does not link without the library. A checked program linked with `-static`
crashes at its start. `emu::shared_accesses_checked()` in [shared_races.h](../emu/shared_races.h) returns the number
of accesses checked in the last launch. Outside API 1. See the [tests](../tests/shared_races/README.md).

## The MXFP4 `mma` needs a definition from you

`mxf4_emu.h` declares `p1::emu_rounding`, and the library does not define it. A program that uses
`p1::mma_mxf4_fragments` must define it in exactly one of its source files, or it does not link:

```cpp
#include "mxf4_emu.h"

thread_local int p1::emu_rounding = 0;
```

NVIDIA's instruction set leaves the rounding of this sum open. Use one of these two values and no other:

- 0 adds the two halves of the sum and then C in FP64, and rounds the result to FP32. Each half is exact, but both
  additions can round.
- 1 adds the 64 products to C one by one in FP32, and rounds after each.

So 0 is not always the exact sum rounded once. With C = 1 and halves of 2^-24 and 2^-60 it gives 1, because FP64
loses the 2^-60 and leaves a tie. The exact sum rounded once is 1 + 2^-23. The comment in the header that says "one
rounding" does not mention it.

A GB10 adds in another way in its FP16 and E4M3 instructions (next section). Whether it does so here is not known: the captures
at hand have the same bytes with 0, with 1 and with that rule.

## The sum inside an `mma`

`emu::mma_fp16` forms its sum as a GB10 does, by [tensor_sum.h](../emu/tensor_sum.h): each addend is cut off 25 bits below the largest
exponent, all are added at once, and the sum is cut off to FP32, toward zero. That is not the exact sum, and nothing is rounded
to nearest. It is held to the words of a real GB10, and so is the block-scaled E4M3 instruction of the opt-in header
[mma_gb10.h](../emu/mma_gb10.h). The BF16 one there takes the same rule without such evidence. Both are outside API 1.
[What is measured and what is not](../tests/mma_gb10/README.md). Another device may add in another way.

For Ada Lovelace (`sm_89`, RTX 4060 Ti), include the opt-in header [mma_ada.h](../emu/mma_ada.h) outside API 1. Its FP16 and BF16 `m16n8k16` instructions run as two sequential `K=8` passes with 24 fraction bits below `2^top` and RTZ truncation; TF32 `m16n8k8` truncates input bits `0..12` and runs as two sequential `K=4` passes with 24 fraction bits and RTZ truncation; E4M3, E5M2, and mixed FP8 `m16n8k32` (FP32 accumulator) run as two sequential `K=16` passes with 13 fraction bits and 14-bit RTZ output. FP16-accumulator `m16n8k16.f16` (`2 x K=8`, `kFrac=24`) and FP8-to-FP16 `m16n8k32` (`2 x K=16`, `kFrac=13`) round to nearest-even FP16 with `Inf` propagation between passes. Dense single-pass `m16n8k8.{f16_f32, f16_f16, bf16_f32}` (`fp16_k8`, `bf16_k8`, `fp16_f16_k8`), `m16n8k4.tf32` (`tf32_k4`, `HMMA.1684`), `m16n8k16.{e4m3,e5m2,e4m3_e5m2,e5m2_e4m3}` with FP32 or FP16 accumulator (`QMMA.16816`), structured sparse `sp_{f16,bf16}_k32` / `sp_f16_f16_k32` / `sp_tf32_k16` (`psel` 0..1; `m16n8k32.f32.f16.f16.f32` traps on `psel` 2..3 on `sm_89` for both `.sp` and `.sp::ordered_metadata` even though `ptxas 13.5` accepts it), `sp_{e4m3,e5m2,e4m3_e5m2,e5m2_e4m3}_k64` (`psel` 0; FP8 sparse with FP16 accumulator is rejected by `ptxas 13.5` on `sm_89`), shorter `sp_{f16,bf16}_k16` / `sp_f16_f16_k16` / `sp_tf32_k8` (`psel` 0..3), and E5M2 conversions (`cvt_e5m2x2_rn_satfinite`, `e5m2x2_to_f16x2`) are included ([measurements and edge checks](../tests/mma_ada/README.md)). Legacy `m8n8k4.{f16,bf16}` are software-lowered to `FMUL`/`FFMA` by `ptxas 13.5` on `sm_89`; `DMMA.884` (`m8n8k4.f64`) is exact FP64 and outside `mma_ada.h`.

## Finite tensor reference

Include [mma_exact.h](../emu/mma_exact.h) explicitly for the experimental
[FP16 and BF16 mathematical reference](../tests/mma_exact/README.md).
It sums finite products and the FP32 bias exactly, then rounds once to FP32.
It is outside API 1. Existing kernel wrappers and inline PTX traps are unchanged.

## Launch through a configuration

Include [launch_ex.h](../emu/launch_ex.h) explicitly, before or after `cuda_builtins.h`, for `cudaLaunchKernelEx`. It is
outside API 1. A launcher that fills in a `cudaLaunchConfig_t` then runs unchanged. The rest of the CUDA runtime is still missing.

| Part | What it does |
|---|---|
| Geometry | The grid, the block and the dynamic shared memory go to `emu::run_grid` as they are, with its limits. |
| Arguments | Each is converted to its parameter's type once. Every thread has its own copy. Parameters must be trivially copyable values. |
| Order | The grid is complete when the call returns, whatever the stream. |
| Attributes | Programmatic serialization and priority are accepted and change nothing. |
| Result | 0, or the process stops. An error code could go unseen, because launchers may discard it. |

It stops on: no configuration or kernel, attributes counted and not given, any other attribute, an empty grid, a grid over
2147483647 x 65535 x 65535, a block over 1024 threads, a launch from inside a kernel, and all that `emu::run_grid` stops on.

It does not find a missing wait for the kernel before, a missing dependency between streams, a block over the kernel's
`__launch_bounds__`, shared memory over 48 KiB without `cudaFuncSetAttribute`, or parameters over the device's size limit.
[Its check](../tests/launch_ex/README.md) has the details.

## Finite tensor inputs

[tensor_inputs.h](../emu/tensor_inputs.h) provides opt-in finite E4M3 pair
conversion and a bounds-checked 16-byte load from a caller-supplied allocation.
[Its tests](../tests/tensor_inputs/README.md) list the mappings and
limits. These helpers are outside API 1 and do not redirect inline PTX.

## Limits of a result

The emulator does not model time, caches, occupancy or the memory order of a device. Equal bytes here show what the
kernel computed on the CPU. They do not show what a GPU computes.
