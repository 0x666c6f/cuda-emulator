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
| Blocks | One after the other, in configurable order | Blocks never overlap in time, so a kernel whose blocks wait for each other is not supported. |
| Threads | Fibers on one host thread. The default warp order is drawn anew at block barriers; opt-in fixed, seeded and interleaved orders are available. | A wrong order can be found, but one run does not show that there is no race. See [adversarial scheduling](#adversarial-scheduling-and-byte-comparison) and the [shared/registered-global race check](#opt-in-race-check-for-shared-memory). |
| Barriers | `__syncthreads`, `__syncwarp(mask = 0xffffffffu)` | Checks source site, participant membership and rendezvous generations. Calls from the host or a warp callback stop outside a running lane. A warp mask synchronizes only its named lanes; disjoint groups can progress independently. Refuses missing participants, deadlocked mask/site disagreements, and mixed warp instructions. Arbitrary skipped source-loop iterations at a single site are not inferable if every participant still makes the same number of rendezvous. See [barrier controls](../tests/barrier_guard/README.md). |
| Block count and all-true vote | Opt-in `__syncthreads_count(int)` returns how many threads of the block have a nonzero predicate. Opt-in `__syncthreads_and(int)` returns 1 if all have one and 0 otherwise. | Define `CUDA_EMU_ENABLE_SYNCTHREADS_COUNT` or `CUDA_EMU_ENABLE_SYNCTHREADS_AND` before `cuda_builtins.h`. Outside API 1. All threads must take part: a kernel in which a thread ends before the vote stops. Same site limits as block barriers. They are macros of one argument, as `__syncthreads_or` is: put a predicate with a comma outside round brackets, such as `pick<1, 2>(x)`, in brackets of its own, or it does not compile. See [tests](../tests/block_votes/README.md). |
| Block vote | Opt-in `__syncthreads_or(int)` returns 1 for any nonzero predicate in the block and 0 otherwise. | Define `CUDA_EMU_ENABLE_SYNCTHREADS_OR` before `cuda_builtins.h`. Outside API 1. Same site and participation limits as block barriers. See [tests](../tests/syncthreads_or/README.md). |
| Warp | `__shfl_xor_sync`, `__shfl_up_sync`, `__ballot_sync` | All 32 lanes, 32-bit values, one offset for the warp. |
| Memory | Shared and global memory, `cp.async` with groups and waits, `__ldg` from the registered weights | Checks copy alignment, shared bounds and the full registered range for `__ldg`. Ordinary global loads have no general bounds check. |
| Tensor | `ldmatrix` x4 b16, `mma` m16n8k16 for FP16, the MXFP4 `mma` with its operand layout | The FP16 one adds [as a GB10 does](#the-sum-inside-an-mma). For the opt-in signed byte instruction see [m16n8k32](../tests/mma_s8/README.md). |
| Numbers | FP32 multiply, add, subtract, fused multiply-add and round to integer; FP16 conversion | Set the host to round to nearest, ties to even, with gradual underflow. In particular, `__fmul_rn` and `__fadd_rn` use the [host rounding mode](../tests/host_rounding/probe.cpp). Build the caller with `-ffp-contract=off`. |
| Inline PTX | None. A kernel's wrappers call the functions above, and [ptx_traps.h](../emu/ptx_traps.h) makes `asm` stop the process. | The emulator does not read PTX. |

Only unsigned 32-bit add, OR, AND and maximum are supported among atomics. The emulator does not support textures, streams,
events or the CUDA runtime itself.

## Registered vector loads

`__ldg` first checks that every byte belongs to the range passed to `emu::weights`.
It then requires an absolute address divisible by 8 for `uint2` and `float2`, or
16 for `uint4` and `float4`, before copying any vector bytes. Keep the underlying
objects alive and suitably aligned. The host two-component structs still have
four-byte alignment on the supported builds. Use `alignas(8)` or stronger on
their storage. The four-component structs retain 16-byte alignment.
`uint3` still represents indices but cannot be loaded with `__ldg`, even with
an explicit template argument. Scalar loads retain their existing type rules.

See the [CUDA vector alignment table and low-level loads, §5.4.8.3](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html)
and [device memory size and alignment](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#device-memory-accesses).
These diagnostics do not model cache behavior or predict the result of a misaligned device access.

## Packed FP8 capture

[Six raw conversions on one GB10](../tests/fp8_gb10/README.md) match
402,108 packed host results, including the observed NaN bits. The replay
also checks the NaN class of each element. The sample does not establish
a general NaN encoding rule. A separate [GB10 composition capture](../tests/e4m3x2/README.md#gb10-composition)
checks both packed fragments and the output of block-scaled E4M3 MMA
on dense and exceptional tiles, with two deliberately altered paths.

## Opt-in packed E4M3

Include `e4m3x2.h` explicitly. These raw C++ conversions are outside API 1.

- `emu::cvt_rn_satfinite_e4m3x2_f32(uint32_t a, uint32_t b)` takes FP32
  bits in instruction order, a high and b low, and returns a 16-bit pair.
- `emu::cvt_rn_satfinite_e4m3x2_f16x2(uint32_t x)` preserves halfword order.
- `emu::cvt_rn_f16x2_e4m3x2(uint16_t x)` expands to two halfwords.

Narrowing rounds once to nearest, ties to even. Finite overflow and
infinities saturate to signed 448. Signed zeros and subnormals are
supported. Expansion is exact for finite inputs. NaNs stay NaNs, with
host encodings 7f and 7fff. The separate finite-only tensor input helpers
still reject NaNs. See [conversion and warp checks](../tests/e4m3x2/README.md).

No nonsaturating narrowing, alternate rounding, scaling during conversion,
ReLU, exceptions or inline PTX. The block-scaled MMA is unchanged.

## Opt-in packed E5M2

Include `e5m2x2.h` explicitly. These raw C++ conversions are outside API 1.

- `emu::cvt_rn_satfinite_e5m2x2_f32(uint32_t a, uint32_t b)` returns a
  16-bit pair directly. In PTX source order a gives the high byte and b the low byte.
- `emu::cvt_rn_satfinite_e5m2x2_f16x2(uint32_t x)` preserves halfword order.
- `emu::cvt_rn_f16x2_e5m2x2(uint16_t x)` expands to two halfwords in a 32-bit word.

Narrowing rounds once to nearest, ties to even. Both signs of zero survive.
Subnormal results are supported. Finite overflow and infinities clamp to
signed 57344. Expansion is exact for finite inputs and retains infinities.
NaNs remain NaNs. The chosen CPU encodings 7f and 7fff are host conventions,
with no device payload guarantee. See [boundary cases and source basis](../tests/e5m2x2/README.md).

No nonsaturating narrowing, alternate rounding, scaling, ReLU, exceptions,
other source formats or inline PTX. No change to E4M3, MMA or default headers.

## Opt-in UE8M0 scale conversion

Include `ue8m0x2.h` explicitly. These raw C++ functions are outside API 1.
They implement the packed forms used by NVIDIA CUDA 13.0's public FP8 headers.
Choose exactly one of `rz` and `rp`, and either include or omit `satfinite_`.

- `emu::cvt_{rz,rp}_[satfinite_]ue8m0x2_f32(uint32_t a, uint32_t b)`
  returns a 16-bit pair. In instruction order, a produces the high byte and b the low byte.
- `emu::cvt_{rz,rp}_[satfinite_]ue8m0x2_bf16x2(uint32_t x)` preserves halfword order.
- `emu::cvt_rn_bf16x2_ue8m0x2(uint16_t x)` preserves byte order in the 32-bit result.

Discard the sign first. Round the magnitude down (rz) or up (rp) to a power of two.
Codes 00 through fe mean 2^(code − 127). Both zeros and magnitudes below the minimum
give 00. Rounded overflow and either infinity give ff, or fe with finite saturation.
Any NaN gives ff in all four cases. Expansion is exact for finite inputs, including
00 → 0040. For ff we choose the CUDA host quiet NaN 7fff. Device NaN bits are unverified.

No scalar or direct FP32 expansion instruction, nearest narrowing, alternate modifiers,
exceptions, arbitrary rounding enums or device execution. No change to MMA or model math.
See the [source references, witnesses and checks](../tests/ue8m0x2/README.md).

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

## Alignment

`cuda_runtime.h` has `__align__(n)`, with the text that CUDA has for GNU C++. A caller that defines the same text itself gets no warning. Outside API 1.
See the [test](../tests/align/check.cpp).

## Integer functions

Include [integer.h](../emu/integer.h) for CUDA's integer functions that have one exact answer for every input. They are outside API 1,
and a file that does not include the header keeps its own definitions.

| Group | Names |
|---|---|
| Bits | `__ffs`, `__ffsll`, `__popcll`, `__clzll`, `__brev`, `__brevll`, `__fns`, `__nv_bswap16`, `__nv_bswap32`, `__nv_bswap64` |
| Products | `__mulhi`, `__umulhi`, `__mul64hi`, `__umul64hi`, `__mul24`, `__umul24` |
| Sums | `__sad`, `__usad`, `__hadd`, `__rhadd`, `__uhadd`, `__urhadd`, and `__dp4a`, `__dp2a_lo`, `__dp2a_hi` with packed `int` or `unsigned` |
| Shifts | `__funnelshift_l`, `__funnelshift_lc`, `__funnelshift_r`, `__funnelshift_rc` |
| Two parts of 16 bits, four of 8 | `__vadd2` and `__vadd4`, and all others of that form: absolute values, sums, differences, averages, minimum, maximum, `__vcmp…`, `__vset…`, `__vsad…` |
| Two or three operands | `__vimax3_…`, `__vimin3_…`, `__viaddmax_…`, `__viaddmin_…`, `__vibmax_…`, `__vibmin_…`, and the `_relu` forms |

`__fns` stops for a base above 31, which CUDA does not define. The dot products with `char4`, `uchar4`, `short2` or `ushort2` are not there.
The answers are those of a GB10 for the inputs of the [tests](../tests/integer/README.md).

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

## Opt-in warp votes

Define `CUDA_EMU_ENABLE_ANY_SYNC` for `__any_sync` or `CUDA_EMU_ENABLE_ALL_SYNC` for `__all_sync` before the first include of
`cuda_builtins.h`. The switches are independent of each other, and the names are outside API 1.

Each gives every lane 1 or 0: whether any lane, or every lane, has a nonzero predicate. **All 32 lanes must take part with the full
mask.** CUDA also takes a mask of some lanes, and leaves out threads that have ended; here both stop. A call on the host or in a callback of
the scheduler stops before it looks at the mask. Lanes at different votes stop, also where the answers agree. Two calls of the
same vote at different places in the source are not told apart, as with the ballot. A vote orders no memory: see
[the race check](#opt-in-race-check-for-shared-memory) and the [tests](../tests/warp_votes/README.md).

The predicate is an `int`, as in CUDA, so 0.5f and `1LL << 32` are converted to 0 and vote no. `__ballot_sync` of API 1 is older and takes a
`bool`: there both vote yes, and CUDA, which takes an `int` there too, gives no bit. Write `p != 0` for a predicate that is no `int`.

Or define `CUDA_EMU_ENABLE_BALLOT_INT` before the first include of `cuda_builtins.h`, best for the whole program: then the ballot takes an
`int` as in CUDA, outside API 1. Without it nothing changes. See its [limits and tests](../tests/ballot_int/README.md).

A warp can meet at the same vote or shuffle of a program and of its shared library, also one with hidden names. `ldmatrix` and `mma` stop there.
See [how to build one](../tests/ballot_library/README.md).

## Warp instructions where no lane runs

Every shuffle, ballot, `ldmatrix` and `mma` goes through `emu::warp_op`. It stops with `a warp instruction outside a running lane` on the host, and in a callback of the scheduler, where the
current lane is suspended, before it copies an input or changes that lane. A wrong mask, width or offset of a shuffle or ballot is told first. See the [tests](../tests/vote_lane/README.md).

That is no promise for what an instruction does before it: `p1::mma_mxf4_fragments` and the functions of `mma_exact.h` and `mma_s8.h` read their operands first.
A pointer that is wrong there can still end the process in another way.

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

## Adversarial scheduling and byte comparison

The default warp traversal is unchanged. For diagnostic runs set `CUDA_EMU_WARP_ORDER` to one of:

| Value | Meaning |
|---|---|
| `legacy` (or unset) | Existing pseudo-random warp order at block barriers, each warp runs to its next block boundary. |
| `ascending` / `descending` | Fixed warp order within each block phase, each warp runs to its next block boundary. |
| `seeded:N` | Deterministic shuffled warp order within each block phase. |
| `interleaved:N` | Deterministically shuffle the runnable warps each round; each gets one turn to its next emulated collective or block boundary. |

Seeds are unsigned decimal 32-bit integers. `CUDA_EMU_BLOCK_ORDER=ascending`, `descending` or `seeded:N` independently permutes whole blocks. Interleaving is only between emulated warp rendezvous, not individual scalar instructions or concurrently resident blocks. The schedule changes execution order, **not** memory-order guarantees.

To compare exact output bytes (including registered outputs and guard regions the fixture chooses to capture), use a command which restores identical inputs on each invocation and writes a nonempty raw file to the `{output}` argument:

```sh
python3 tools/check_schedules.py --report evidence.json -- ./my_fixture '{output}'
```

The tool runs 15 fixed block/warp combinations in fresh processes, rejects failures, timeouts, missing/empty output and any byte or length difference, and records the output sizes, hashes and first differing offset. The comparison is not an independent numeric oracle: a fixture still needs an expected result or independent reference. These CPU schedules are neither exhaustive nor physical GPU performance/race certification.

## Opt-in race check for shared memory

Explicitly registered global memory is also supported; see the scope and registration rules below.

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

The process then stops at the second of two unordered accesses to the same checked byte if two device threads make them and
at least one is a store (except compatible supported relaxed atomics on the same aligned object). Same-lane program order,
completed block barriers, and actual participants of `__syncwarp(mask)` establish ordering, including transitive ordering across
overlapping masks. A relaxed atomic operation does not order other memory. Two stores of the same value are a race too.
`addr2line -i -e PROGRAM CODE` gives the reported code locations' lines if the file was compiled with `-g`.

The check adds no wait, changes no value and leaves the order of the lanes as it is. On the path that a run takes, whether
there is a race does not depend on the seed. Which pair of accesses is named first can. So can the message for a store to
the source of another lane's `cp.async`: it is the one for a copy in flight, or a data race once that lane has waited.

| Checked | Not checked |
|---|---|
| Loads, stores and copies in dynamic shared memory and explicitly registered global ranges | Unregistered global memory, and `__shared__` arrays with a size of their own |
| `memcpy`, `memmove` and `memset`, also of a fixed size | Other library functions, such as `memcmp`. `__builtin_memcpy` and its like by that name, inline assembly, and functions marked `no_sanitize` |
| The rows of `emu::ldmatrix_x4`, each as a load by the lane that gives its address | What another function given to `emu::warp_op` loads |
| `cp.async`, as a store where it is issued and one where the thread waits for it, in every build type | An ordered plain store between the two, which the wait overwrites |
| A read of the destination of a `cp.async` between its issue and its wait, by any lane of the block, whatever barriers are around it. An atomic is such a read too, whether or not it changes the word. The launch stops before the next plain store to one of these bytes, which is the wait's at the latest. An atomic update does not stop it. A data race found by then is reported instead | What the kernel does between the read and that store |
| A store by any lane of the block to the source of a `cp.async` before the wait, in registered global memory. It stops before the store, except where the store runs before the issue and no barrier orders the two: that stops at the copying lane's next barrier or wait | The same where the source is unregistered or is in shared memory |
| The supported unsigned relaxed atomics above, with same-object atomic pairs exempted | Fences and other atomics: a file with one does not link; nonrelaxed atomics on checked memory are refused |

A read in flight finds what is in the emulator's memory, as without the check: the pattern 0xA5, or what a plain store or an atomic
update has put there since the issue. A plain store here is also a `memcpy` or `memset`, the issue of another `cp.async`, or the store
of a wait. An atomic update after the read returns, and later reads find its result. Of several such reads the message names one,
and not always the first: it can be the atomic update ([rule](../tests/async_pending/README.md)).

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
of instrumented shared-memory accesses checked in the last launch. Outside API 1. See the [shared tests](../tests/shared_races/README.md).

To check global memory too, call `emu::register_global_memory(base, bytes)` for each disjoint live device allocation before
`run_grid`; call `emu::clear_global_memory()` when done. Registrations are host-thread-local and persist until cleared. Each
serial kernel launch resets global history; running blocks serially in the emulator does **not** order different CTAs' accesses
within that launch. Actual checked ranges and global registration offsets are reported; `emu::global_accesses_checked()` returns
the last launch's number of intercepted nonempty accesses to registered buffers. Private host/fiber storage and unregistered
addresses are not checked. An overlapping/invalid registration or access straddling a registered boundary is refused. This
opt-in check does not discover all device allocations, model concurrent streams or certify hardware scheduling. See the
[global and masked-clock tests](../tests/global_races/README.md).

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

## Square root and narrowing to BF16

Include `sqrt_bf16_rn.h` explicitly. These internal operations keep subnormals and round to nearest, ties to even.
`__fsqrt_rn` takes binary32, keeps signed zeros and positive infinity, and returns a quiet NaN for negative nonzero
inputs. The square root uses integer squares and exact midpoint comparisons. `emu::bf16_rn` returns the BF16 bits
in a 16-bit word. `emu::bf16x2_rn(high, low)` places the first operand in bits 31 through 16 and the second in
bits 15 through 0. Overflow rounds to signed infinity. The local canonical NaN words are 0x7fffffff and 0x7fff.
No device NaN sign or payload is promised.

These helpers do not implement approximate, directed, saturating, stochastic or flush-to-zero variants, exception
flags, a CUDA BF16 class or automatic translation of PTX. API 1 and ABI 2 are unchanged.
The `sqrt_bf16_rn_values` test uses exact integer distances on a grid with step 2^-149. The separate optional
`sqrt_bf16_probe` target reads one 63,520-byte little-endian fixture on stdin and writes 40,224 bytes on stdout.

## Limits of a result

The emulator does not model time, caches, occupancy or the memory order of a device. Equal bytes here show what the
kernel computed on the CPU. They do not show what a GPU computes.
