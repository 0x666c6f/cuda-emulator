# Global load and store operators in inline PTX

The [inline pass](INLINE_PTX.md) handles the 269 distinct load and store spellings emitted by
CUDA 13.5 for ten families of 34 overloads. These are PTX instructions. The C++ intrinsic names
have a separate implementation and census. The matrix here comes from the device compiler,
independently of the pass. See [the generator](../tests/ptx_cache/generate.py).

| CUDA input to nvcc | Instruction family | Elements and shape | Distinct opcodes | GB10 evidence |
|---|---|---|---:|---|
| `__ldca`, `__ldcg`, `__ldcs`, `__ldlu`, `__ldcv` | `ld.global.{ca,cg,cs,lu,cv}` | A | 145 | Cases 0 to 169 |
| `__ldg` | `ld.global.nc` | B | 8 | Cases 170 to 203 |
| `__stwb`, `__stcg`, `__stcs`, `__stwt` | `st.global.{wb,cg,cs,wt}` | A | 116 | Cases 204 to 339 |
| Additional register widths | Same opcodes, every other allowed register class | A and B | 0 new | Cases 340 to 690 |

* **A** includes scalar `b16` and `b32`, and scalar, `v2` and `v4` of `s8`, `u8`, `s16`,
  `u16`, `s32`, `u32` and `f32`. The 64-bit `s64`, `u64` and `f64` have scalar and `v2` only.
* **B** includes `b8`, `v2.b8`, `b16`, `b32`, `v2.b32`, `v4.b32`, `b64` and `v2.b64`.

All operations transfer exactly the requested number of bytes, aligned to the total access size.
Each signed narrow load extends the sign of its own element. Unsigned and bit loads zero-extend.
Stores take the low bits of each register. These are the PTX
[operand size rules](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#operand-size-exceeding-instruction-type-size).
Integer and bit operands use `h`, `r` or `l` registers at least as wide as the element.
Floating operands use `f` or `r` for 32 bits and `d` or `l` for 64. No arithmetic touches
their bits, including signaling NaNs. Vector registers must all have the same kind.

[Cache hints](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#cache-operators)
do not change these results for aligned, live, non-racing device memory. The implementation uses
a contiguous copy and per-element bit operations. It makes no prediction about cache residency,
performance or ordering of concurrent accesses. It does not cover system memory, MMIO, peer
access, or stale data in caches. Every `.nc` access must lie in the region registered by
`emu::weights`. The pass rejects null or misaligned accesses, stores intersecting weights and
addresses in the current registered shared allocation. As for ordinary CUDA C++ loads, the
caller must supply valid global objects. A host pointer alone cannot prove that condition.

## Device math in the same file

Include the C++ standard and emulator headers, then `device_math.h` for the
device math names, then `ptx_traps.h` as the final header before the device
code. The public `rsqrt` macro must survive inclusion of the PTX
header. The CPU controls check both spellings in one
kernel. The full PTX approximation digest is part of `inline_ptx_gb10`.

## Hardware replay

The same [source](../tests/ptx_cache/cache.cu) runs raw PTX in the emulator and on the GPU.
The GPU also executes the actual CUDA intrinsic on each row. A separate
[byte oracle](../tests/ptx_cache/oracle.py) checks the source permutation, low bytes,
widened registers and untouched bytes. There are 2,048 inputs per case including every byte
at every accessed offset, both signs of zero, normal and subnormal data, infinities, signaling and
quiet NaNs, and mixed words. A result record contains 16 payload bytes and 32 register bytes.
Unused bytes retain the guard value `0xa5`. The total 67,928,064 bytes include these guards.
[The captured digests](../tests/ptx_cache/gb10.json) include both independent device paths.

The CTest `inline_ptx_cache` checks the same 1,415,168 records without CUDA. It additionally
builds a wrong program in which a signed load becomes unsigned and one vector store has
reversed elements. It requires the exact two error patterns, including the guard bytes,
and separately checks 21 malformed or invalid cases. The byte-boundary check
permits writes immediately before and after the read-only region, rejects its
first and last bytes, then checks sign extension into a 64-bit register. The
64-bit register does not turn a one-byte access into an eight-byte access.

Recreate the hardware evidence from the source root using CUDA 13.5 on an allocated GB10.
Run the executable inside the allocated device job. All other commands can run on a CPU.

```sh
work=$(mktemp -d)
testdir=tests/ptx_cache
python3 -IB "$testdir/generate.py" "$work"
nvcc -std=c++17 -O3 -ptx -arch=compute_121a "$work/inventory.cu" -o "$work/inventory.ptx"
python3 -IB "$testdir/generate.py" "$work" --inventory "$work/inventory.ptx"
nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -lineinfo -I"$work" "$testdir/cache.cu" -o "$work/cache"
(cd "$work" && ./cache && sha256sum cache.in cache.out native.out)
python3 -IB "$testdir/oracle.py" "$work" --native
ctest --test-dir build -R '^inline_ptx_cache$' --output-on-failure
```
