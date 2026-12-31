# Generic relaxed memory instructions on GB10

An instruction that reads, changes and writes a single word has to preserve the **old** value as well as the new one. The low and high halves of a 128-bit compare belong to one comparison. A short update has to leave the surrounding bytes untouched.

## Measured forms

In this table `S` is each of `cta`, `cluster`, `gpu` and `sys`. The [generator](../tests/ptx_relaxed/generate.py) produces literal assembly statements. Its column list gives byte offsets and widths. The translator lowers each instruction through the generic atomic, load and store route of `emu/ptx_generic.h`, the one `cuda::atomic` uses. These tests check that route against GB10.

| Instruction | Fields | Operation and evidence |
| --- | --- | --- |
| `ld.relaxed.S` | b16, u16, s16, b32, u32, s32, f32, b64, u64, s64, f64, b128 | Relaxed host load. Check the word and the entire backing region. |
| `st.relaxed.S` | b16, b32, b64, b128 | Relaxed host store. Check the final bytes and both guard words. |
| `atom.cas.relaxed.S`, `atom.exch.relaxed.S` | b32, b64, b128 | Compare and swap, or exchange. Check the prior word and the replacement separately, including failure on a high-bit difference. |
| `atom.add.relaxed.S` | u32, s32, u64, f32, f64 | Update with unsigned wrap or memory-specific floating addition. Check all special-value rails. |
| `atom.min.relaxed.S`, `atom.max.relaxed.S` | u32, s32, u64, s64 | Compare integers by signed or unsigned order. Signed keys invert the sign bit. |
| `atom.and.relaxed.S`, `atom.or.relaxed.S`, `atom.xor.relaxed.S` | b32, b64 | Word update. Preserve untouched bits. |
| `red.and.relaxed.cta.b32` | b32 | A reduction without an output register. Check the stored value and reduction across two warps. |

These are 164 forms from the CUDA atomic templates and one cooperative-groups reduction. They need the opt-in inline translator. Atomic operations and reductions also need `CUDA_EMU_ATOMICS` and otherwise stop with `requires CUDA_EMU_ATOMICS`. Loads and stores do not. The supported objects are naturally aligned, live, scalar words of a single access width in global memory or this block's shared region. Ordinary host allocations must remain valid throughout the kernel. A registered word must have a matching memory binding. A 16-byte load requires writable backing because the host implements it with a read-modify-write. It stops on read-only weights.

Use the stated scopes only when they cover all participating lanes. Within the measured one-device domain the host performs an atomic operation with no extra synchronization of surrounding data. Strong operations on one location do not imply a cross-address ordering. The [PTX memory consistency model](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#memory-consistency-model) and [atomic instructions](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-atom) describe these guarantees.

The test covers a finite sequence of operations. There is no new polling or progress mechanism. It gives no result for host/device concurrency, peer or distributed shared accesses, memory-mapped I/O, mixed-size races or an algorithm that requires one particular interleaving. With race instrumentation the route reports these operations to the race check, and the test runs them there. The corresponding CUDA C++ APIs have their own implementations and tests.

## Reproducible values and the double-NaN exception

[The numeric probe](../tests/ptx_relaxed/relaxed.cu) visits 65,536 inputs in each of two memory spaces. It saves 21,626,880 instruction observations and checks guard bytes around each access. A separate [integer reference](../tests/ptx_relaxed/oracle.cpp) inspects 34,734,080 fields, including every short encoding, signed minima, overflow, halfway cases, signed zeros, subnormals, infinities and NaN signs and payloads. Treating a signed comparison as unsigned changes 2,096,672 fields. Comparing only the lower half of a wide CAS changes 87,296. A flipped bit in the high CAS result must fail both the digest and the reference.

On this device global FP32 addition flushes subnormal inputs and outputs, shared addition retains them. Global FP64 addition prioritizes a NaN in the incoming operand and preserves the payload. Shared FP64 addition quiets a NaN. For two inputs whose quiet NaNs differ, changing the assembler optimization level reversed the two operands of the floating instruction in the generated shared CAS loop. The old value still agreed. Of the 34,734,080 fields, 148 differed, all four scopes for the same 37 pairs.

The emulator keeps the old NaN, made quiet, as GB10 does at the default ptxas level, which is also what `cuda::atomic` gives in [the generic replay](../tests/ptx_generic/README.md). The regular comparison replaces just the incoming operand for these 37 shared pairs with one. Running the probe with `all` keeps both NaNs. Its GB10 capture at the default level has the same bytes as the regular one, and the `-Xptxas=-O0` capture differs in exactly the 148 fields. [The test](../tests/ptx_relaxed/check.py) pins both hashes, requires the emulator's `all` run to equal the default-level capture, and replays the 148 updates one by one: each must give the default-level word, not the `-O0` one, and leave its neighbours intact. **Limitation:** for two shared FP64 NaNs whose quiet forms differ, a kernel built with `-Xptxas=-O0` gets the other payload on GB10. The emulator follows the default build.

## Ordering and contention

[The history probe](../tests/ptx_relaxed/history.cu) runs 2,048 independent blocks of 64 lanes per experiment. It alternates memory space and cycles the four scopes. It records whole 128-bit exchanges, compare-and-swap results and load/store pairs along with wrapping additions, reductions and guards. Two explicit lane orders reproduce both 8,519,680-byte files exactly.

Without an imposed order there is no unique answer. [The checker](../tests/ptx_relaxed/trace.py) reconstructs the chain of exchanges, the sole winner of the first compare-and-swap, the permutation of old addition values, complete untorn stores, an acyclic order of writers and the final reduction. Eleven altered histories must fail. The observed orders vary between the GPU and CPU. The checks concern the required per-location properties only.

## Replay

From the repository root, with the CPU tests built, run the following command.

```sh
ctest --test-dir build -R '^inline_ptx_relaxed$' --output-on-failure
```

Hardware captures used CUDA 13.5.79 on GB10 with `-std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a` and either `-Xptxas=-O3` or `-Xptxas=-O0`. Generate `run.inc` by invoking `python3 -IB generate.py .` in a scratch copy of the test directory. Compile `relaxed.cu` and `history.cu` separately. Run the numeric probe normally and with `all` in separate output directories. Both the numeric and contention input formulas are in the test. The digest list is in `check.py`.

For the third hardware build the generator took the preprocessed device translation unit from nvcc as a second argument. It used the original 165 inline templates, including their input and output constraints, local `.b128` declarations and two 64-bit registers. The [test driver](../tests/ptx_relaxed/check.py) accepts the same optional final argument. It checks the generated statements and reproduces all three ordinary numeric files. The toolkit headers are not redistributed.
