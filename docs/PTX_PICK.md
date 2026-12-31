# Integer comparisons, register groups and selection on a GB10

A packed minimum can take the high half from one input and the low half
from another. Several CUDA operations also return which input won. A
tie must choose the first input in the tied lane. Rounding or a host
floating comparison has no part in these operations.

## What runs

The [register test](../tests/ptx_pick/pick.cu) executes 930 distinct
PTX spellings in this group. The tests include existing instructions
(`mov.u32`, `mov.u64`, `mov.pred`, `mov.b128`, `setp.ne.u32`, `selp.u32`
and `selp.b32`). Registered special values continue through the existing
handlers. A declared local with a doubled percent takes priority over an implicit
64-bit special-register read. A local must be assigned before use.
Unsupported special-register reads fail by opcode.
Previously available scalar arithmetic keeps its original path.
The number of spellings includes aliases and modifier combinations.
It is independent of the number of CUDA APIs or production kernels.

| Instruction | Stand-in | Checked behavior |
| --- | --- | --- |
| 13 `mov` spellings | Register read, exact bit cast, or pack and unpack | Signed, unsigned and bit types of 16, 32 and 64 bits, `b128`, `f32`, `f64` and predicates |
| 11 `selp` spellings | Select raw bits with a local predicate | Same scalar types except predicates and `b128`. Includes negation, signed zeros and NaN payloads |
| 42 `add`, `min`, `max` spellings | `integer_lanes` in [ptx_inline.h](../emu/ptx_inline.h) | Both signs, widths 16, 32, 64, two halfwords and four bytes. Both orders of `.relu` for signed 32, 16x2 and 8x4 min and max |
| 216 `setp` spellings | Compare integer words and update one or two predicates | 54 relations and operand types, each on its own and with `and`, `or` or `xor` |
| 648 `set` spellings | Same relations and Boolean controls, written as words | True gives all bits set in `u32` or `s32` and exactly +1 in `f32`. False gives all bits clear |
| `shfl.sync.bfly.b32` around `mov.b64` | Two 32-bit lane exchanges with independent reassembly | Every XOR mask from 0 to 31, checked as unsigned 64-bit words and doubles |

For 16, 32 and 64 bits, bit comparisons cover equality and inequality.
Signed comparisons add the four ordering relations. Unsigned comparisons
also cover `lo`, `ls`, `hi` and `hs`. Flipping the sign bit before unsigned
ordering reproduces signed ordering, even at the minimum value. Each
sum wraps at its own lane width. The signed clamp is applied to the
chosen lane, after comparison.

For `setp.cmp.and p|q, a,b,p`, let `c` be the **old** value of `p` and
`t` the comparison. The first result is `t && c`. The second is
`(!t) && c`. The same placement of the negation applies to each Boolean
operation. The translator captures both inputs before either write.
Just taking `!p` after the first write fails for 14,155,776 comparisons
in this replay. See [PTX ISA section 9.7.7](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#comparison-and-selection-instructions-setp).

The low part is first in [register vectors](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-mov).
The measured shapes, in bits, are 16 ↔ 2×8, 32 ↔ 4×8 or 2×16, 64 ↔
4×16 or 2×32, 128 ↔ 4×32 or 2×64. Discarded destinations are `_`.
Both integer and floating registers can supply the 32-bit or 64-bit parts
of a bit move. No floating operation can quiet a NaN on these paths.

## Device and CPU evidence

CUDA 13.5.79 compiled three versions for `sm_121a`. Each processes the
same 262,144 rows in four equal panels. The first supplies every
halfword in each lane. The second gives every ordered pair of bytes in
each position. The third forces equality. The last starts with the
Cartesian product of 23 edge words with both control bits, then uses a
fixed integer generator. The controls include subnormals, infinities,
both zero signs and positive and negative NaN encodings.

* The inline CUDA program and the translated C++ produce the same
  [six digests](../tests/ptx_pick/gb10.json), covering 325,058,560 bytes
  including 6,291,456 input bytes. A separate [integer oracle](../tests/ptx_pick/oracle.cpp)
  checks all five outputs using wide signed arithmetic. The comparison
  file stores five binary answers per byte. Any noncanonical output,
  including a negative zero instead of a positive zero, sets an error bit.
* CUDA's own 36 `__vi...` functions and two `__shfl_xor_sync` overloads
  reproduce the 60,817,408-byte input and output subset. The CPU test
  compares the existing emulator APIs too. Its packed results include
  791,892 equal selection lanes and 1,961,358 wrapped additions.
* The optional [header replay](../tests/ptx_pick/header.py) selects
  the actual device definitions from the measured `crt/device_functions.hpp`
  locally. It renames the C++ functions to avoid collisions and leaves
  their 36 assembly blocks unchanged. CUDA, translated headers and
  independent templates match the same files. No toolkit headers are
  needed by CTest or copied into the repository.
* The [test driver](../tests/ptx_pick/check.py) deliberately changes
  the second predicate and swaps the two halves of one shuffle result.
  Only those files change and the oracle reports both. It checks 112
  rejected statements under both default and strict translation,
  including 32 spellings for a different GPU family.

A separate [namespace probe](../tests/ptx_pick/names.cu) sorts eight pairs
per thread in unsigned order. Seven locals use the exact names of special
registers including `%%clock64` and `%%gridid`. The eighth is a control.
Changing all eight to fresh names gives identical device code at each
assembler setting (`-Xptxas=-O3` and `-Xptxas=-O0`). All four runs and
both translations reproduce the same 1,048,576 words. Omitting the
exchange changes 520,192. The probe measures local values only.

## Bounds

Use declared locals in a braced template. Escaped locals must be
assigned in that template. Declarations colliding with the 32-bit
special-register table remain outside this subset. Comma lists and numbered
ranges of 1 through 64 elements are accepted. Numbered CUDA inputs
and outputs retain their constraints. Integer immediates must fit the
specified width. Floating immediates here are exact `0f` or `0d` bit
patterns. Keep register widths explicit. Repeated, wholly discarded
or malformed output groups, unreadable sources, unmeasured instruction
modifiers and out-of-scope target forms fail the entire template by
name. Predicate operands do not imply support for arbitrary branches.
Packed `set` is listed in [the target scope](CUDA_SCOPE.md#packed-integer-set-on-gb10).
General PTX assembly and an arbitrary ABI for exchanging registers with
host code are outside this subset.

## Replay

From the repository root, with the emulator built, run

```sh
ctest --test-dir build -R '^inline_ptx_pick$' --output-on-failure
```

The optional local header comparison uses the compiler, the path to
the simulator library, the optimization level and the toolkit include
directory. To repeat the captures, use the same toolkit and a GB10.
Run the executables in separate empty directories. Compare the direct
files with `gb10.json` and `pick.in`, `choose.out` and `exchange.out`
across all three builds.

```sh
set -eu
d="$PWD/tests/ptx_pick"
python3 -IB "$d/check.py" g++ "$PWD/build/libcuda_emulator_sim.a" 3 "$CUDA_HOME/include"
python3 -IB "$d/unsupported.py"
python3 -IB "$d/generate.py" gen
python3 -IB "$d/header.py" "$CUDA_HOME/include" header
mkdir -p direct native extracted
nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -lineinfo -Igen -Xptxas=-v "$d/pick.cu" -o direct/run
nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -lineinfo -Igen -DPICK_NATIVE -Xptxas=-v "$d/pick.cu" -o native/run
nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -lineinfo -Iheader -I"$d" -DPICK_NATIVE header/header.cu -o extracted/run
g++ -std=c++17 -O3 -Igen "$d/oracle.cpp" -o direct/oracle
for v in direct native extracted; do (cd "$v" && ./run && sha256sum ./*.in ./*.out); done
(cd direct && ./oracle)
for v in native extracted; do
  for f in pick.in choose.out exchange.out; do cmp "direct/$f" "$v/$f"; done
done
```

To reproduce the namespace probe, compile `names.cu` in the same fixture
directory for `sm_121a` with CUDA 13.5.79. Use `nvcc -std=c++17 -O3`
with `-gencode arch=compute_121a,code=sm_121a` and the two assembler
settings above, each with and without `-DCOLLIDE`. Run each executable
in a separate folder on a GB10. The [reader](../tests/ptx_pick/check.py)
pins the SHA-256 digests of the source and both output files.
