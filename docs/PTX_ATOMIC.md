# Inline 128-bit atomic operations

These [PTX operations](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-atom)
return the old word. An exchange always writes its argument. A compare-and-swap
writes its replacement only if **all 128 bits** match. The [inline assembly guide](https://docs.nvidia.com/cuda/inline-ptx-assembly/index.html#constraints)
assigns the `q` constraint to a 128-bit register where the compiler supports
`__int128`. The following table describes the opt-in [translator](INLINE_PTX.md).
The CUDA C++ templates and the `__u128Atomic*` entry points remain separate.

| PTX form | Emulator operation | Hardware evidence |
| --- | --- | --- |
| `atom{.relaxed}{scope}{space}.cas.b128` | One 16-byte operation via `emu::atomics::cas` | Returned values after success and failure, including 4,096 equal-low and 4,096 equal-high mismatches |
| `atom{.relaxed}{scope}{space}.exch.b128` | One 16-byte update via `emu::atomics::exch` | Old word, subsequent CAS, neighbor guards |
| `atom.{global,shared}.{cta,sys}.{cas,exch}.b128` | Same operations with the space-first spelling emitted by CUDA 13.5 for block and system variants | Native CUDA calls and direct assembly |
| `mov.b128`, one register from a pair or the reverse | Combine or split two 64-bit limbs, low limb first | Fourth update of every chain assembles the compare and splits the result |

`scope` is absent, `.cta`, `.gpu` or `.sys`. `space` is absent, `.global`,
`.shared` or `.shared::cta`. The defaults are device scope, a generic pointer and
relaxed ordering. A generic register holds a 64-bit pointer into launch shared or
valid ordinary global memory. The explicit shared form uses a 32-bit shared
address. The data must be 16-byte aligned, live, writable and in the indicated
space. The emulator rejects null, misaligned, out-of-bounds shared, known
read-only and shared-as-global targets. It cannot prove the lifetime or size
of an arbitrary C++ allocation.

The host program must enable `CUDA_EMU_ATOMICS` before including the headers
and link `-latomic` where 16-byte operations need compiler runtime support.
The scheduler's relaxed operations model the value returned inside an emulator
launch. A device, system or block scope here does not establish a host/device
synchronization protocol. Race-instrumented builds currently stop by name. The
race runtime has no 128-bit access hook. There is no coverage claim for the race
checker, cross-device processes, host concurrency, cluster shared memory or
acquire/release ordering.

## What was measured

[The same CUDA source](../tests/ptx_atomic/atomic.cu) runs the six native
128-bit intrinsics or an independent matrix of 72 atomic spellings plus moves.
All 12 atomic spellings emitted by the native binary's compiler occur directly
in the matrix. Generic addresses are tried in both memory spaces. For each of
16,384 inputs, 44 cases execute four updates each. Every old word, final
word and both guard words in **720,896 chains** match the GB10 and an
[independent oracle](../tests/ptx_atomic/check_words.cpp) that operates only on
pairs of 64-bit integers. All 81,526,784 output bytes match, including the final
scratch region. The inputs include each one-hot word, its complement, all-zero
and all-one words, signed NaN bit patterns, single-bit changes in both limbs
and mixed random data. Recompiling two actual errors exposed 3,880 wrong
half-comparisons and 16,384 reversed exchanges.

[Contended operations](../tests/ptx_atomic/contention.cu) are checked separately.
Every block has 128 contenders for one location. Exactly one thread must
successfully change the initial word, and all others must get its replacement.
After a barrier every thread exchanges a distinct tag. Starting at the final
word, every predecessor must identify a unique thread. Walking back 128 steps
must use all tags exactly once and terminate at the successful CAS result.
A deliberately injected self-cycle must be rejected. All 1,536 histories passed
in each run. Two actual GB10 histories differed by 472,524 bytes. The digests of
those raw device files are provenance, not targets for reproducing lane order.
CTest compares the validated multisets of old and final values in input tag order.
It verifies the chain before removing the order. The order of a contended update
is deliberately left unspecified.

## Reproduction on a GB10

Use a fresh directory. Build from the repository root with CUDA 13.5 and run
the four device commands on the allocated GPU. The two oracle runs are CPU work.

```sh
set -e
src="$PWD/tests/ptx_atomic"
d="$(mktemp -d)"
python3 -IB "$src/generate.py" "$d"
cd "$d"
nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -lineinfo -I. "$src/atomic.cu" -o atomic
nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -lineinfo -I. -DNATIVE "$src/atomic.cu" -o native
nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -lineinfo -I. "$src/contention.cu" -o contention
g++ -std=c++17 -O2 "$src/check_words.cpp" -o check
./atomic
./native
./contention
mkdir second
(cd second && ../contention)
cmp atomic.in native.in
cmp atomic.out native.out
./check ordered
./check contended
(cd second && ../check contended)
cmp normalized.out second/normalized.out
sha256sum *.in *.out second/*.out
```

The [digest file](../tests/ptx_atomic/gb10.json) pins inputs, outputs, source
and the generated switch. From the repository root use
`ctest --test-dir build -R '^inline_ptx_atomic$' --no-tests=error --output-on-failure`
to replay on the CPU, including the 19 negative cases and the two legal neighbors
of a protected range.
