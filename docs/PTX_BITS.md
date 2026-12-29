# Integer bits in inline PTX on GB10

The translator accepts 84 more instruction spellings with integer registers or local predicates. The existing CUDA functions and their declaration count are unchanged. The replay compares 40,239,104 scalar results with a GB10, including 20 CUDA function calls per field row. An additional hardware sweep covers two adjacent signed search offsets for every 32-bit mask at every legal base.

## What executes

The [integer instruction definitions](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#integer-arithmetic-instructions), [logic and shifts](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#logic-and-shift-instructions) and [byte permute](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-prmt) are the reference. The target for the captures was CUDA 13.5.79, PTX 9.5, `sm_121a`. Below, W means 32 or 64 and N means 16, 32 or 64. S and T each mean either s or u. The implementation is in `emu/ptx_bits.h` and `tools/inline_ptx.py`.

| Spelling | Count | Operation | GB10 evidence |
| --- | ---: | --- | --- |
| `brev.bW`, `clz.bW`, `popc.bW` | 6 | Reverse, count leading zeros, population count | All powers of two and complements, zero, all ones, random full words and paired CUDA calls |
| `bfind{.shiftamt}.SW` | 8 | Highest non-sign bit or distance to that bit, all ones when absent | Both widths, each sign, including equal sign bits |
| `bfe.SW`, `bfi.bW` | 6 | Signed or unsigned shift then extend, or replace the selected bits | Every legal position and length pair in each of two panels, then an independent set |
| `fns.b32` | 1 | Signed rank search in either direction | Every base, registers and literals, native comparison, exhaustive two-offset sweep below |
| `bmsk.{wrap,clamp}.b32`, `szext.{wrap,clamp}.S32` | 6 | Limit field controls, extend at the selected bit | 0 through 255, high control bits set, random full controls |
| `shf.{l,r}.{wrap,clamp}.b32` | 4 | Extract from a concatenated word pair | Four CUDA funnel intrinsics, including shift 32 and larger |
| `prmt.b32` and suffixes `.f4e .b4e .rc8 .rc16 .ecl .ecr` | 7 | Permute bytes, including raw sign replication | All 65,536 selector words, both clean and with other bits in the high half |
| `and or xor not cnot` on `.bN`, first four on `.pred` | 19 | Word or Boolean logic | All short patterns, Boolean input pairs, predicate alias |
| `shl.bN`, `shr.{b,s,u}N` | 12 | Bounded shifts with zero or sign fill | Width boundaries, unsigned, signed and large counts |
| `dp4a.S32.T32` and `dp2a.{lo,hi}.S32.T32` | 12 | Zero or sign extend each byte or halfword and accumulate modulo 2³² | All byte pairs in every byte lane, mixed signs, cancellation and overflow, six matching CUDA forms |
| `lop3.b32`, `lop3.{and,or}.b32` | 3 | Truth table, optional predicate and optional word sink | All 256 tables, all input triples, both predicate inputs, aliased input and output, literal and `"n"` |

The translator requires the matching `h`, `r` or `l` register width. The 32-bit path also accepts unsigned decimal or hexadecimal words and `"n"` immediates. The offset of `fns` accepts signed decimal literals. The truth table is an eight-bit constant. Conditional execution, implicit width conversions and other operand classes are outside this subset. A malformed instruction rejects the whole assembly template. Out-of-domain register values stop at the named operation.

## Two boundaries from the device

**Field controls.** [The PTX specification for extract](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#integer-arithmetic-instructions-bfe) and [the specification for insert](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#integer-arithmetic-instructions-bfi) restrict both control operands to 0 through 255. A separate diagnostic deliberately put other bits into those registers. Using only the low byte happened to predict the three 32-bit operations. For the 64-bit ones, the differences from legally masked inputs were 31,288 for signed extract, 31,668 for unsigned extract and 31,764 for insert. Using the full registers for the wide shifts matched all three observations. None of the 94,720 differences occurred at a legal operand. The translator rejects out-of-range controls on both widths. The diagnostic is kept outside the conformance totals.

**Most negative search offset.** The [rank search](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#integer-arithmetic-instructions-fns) normally returns all ones for a missing bit. With offset `0x80000000` GB10 returns zero even for an empty mask. With `0x80000001` it returns all ones. The first run exposed this at 5,024 positions on each of the inline and CUDA paths. The original low-byte and mathematical-rank reference therefore had 104,768 differences including the out-of-domain controls above.

For a descending search the compiled code reverses the word and subtracts the offset from zero in one register. At the signed minimum this leaves `0x80000000`. Its five selections use unsigned comparisons of population counts with the remaining rank (`ISETP.LT.U32`). Even discarding 31 set bits cannot reduce this rank to a valid count. Every selection goes to the upper half, yielding position 31. Reversing the index gives 0. The final invalid-rank test compares the original magnitude as **signed** (`ISETP.LT`), so a nonnegative population is never smaller than this particular rank. The implementation follows these comparisons without overflowing a signed host integer.

The operand test includes 2,162,688 input triples. It checks registers, an explicit fixed-register input and a literal. The dynamic offset is the signed minimum in 1,052,672 cases. The optimized inline, native CUDA and `ptxas -O0` files agree byte for byte. Against the separate host `__fns` implementation on the initial test base, the dynamic native comparison differed on exactly those 1,052,672 cases. The host function belongs to a different API and is unchanged here. The regular CUDA call in the field fixture uses ranks −35 through 35. The full-offset comparison is explicitly between the inline emulator and the native and inline GB10 builds.

The additional device run enumerated 2³² masks at each of 32 bases for each of the two offsets. There were 274,877,906,944 answers per build. Every result matched. The native and inline builds had identical disassembly, so these are correlated repeats. Each record combines one fixed low part and all 32,768 high parts. Bitwise OR of deviations cannot cancel errors. The test also checks the count and arithmetic sum of the masks in every record. CTest reconstructs the exact 100,663,296-byte reduction and verifies its digest. Only hardware did the full enumeration. These are measurements of the indicated toolchain and device.

## Replay

From the repository root, configure the project and run `ctest --test-dir build -R '^inline_ptx_bits$' --output-on-failure` after building the simulator. A separate in-place panel evaluates all 65,536 short words at each effective shift count plus 31, 0x80000000 and 0xffffffff. Its second input is a permutation of all short words. The check uses integer division and floor rounding for signed shifts. Substituting logical for signed shift changes 622,592 results.

The test translates the same kernel bodies, checks the seven input and output files (256,921,600 bytes) and uses an independent bit-by-bit oracle. It checks 29 strict and fallback refusals and 14 runtime refusals. Additional controls change the permute mode and the selected byte pair. The digest and the oracle must both object, with exactly those two columns affected. Ignoring sign selectors alone changes 183,535 comparisons. Exchanging the funnel directions changes 190,424, and replacing AND with OR in the predicate changes 65,536.

### Regenerate the hardware fixtures

On a GB10 host use a fresh working directory, with `SRC` set to the absolute repository root. Compile the eight executables as one group. Run them on a device only under the local GPU scheduler. The invalid variant is purely diagnostic.

~~~sh
set -eu
f="$SRC/tests/ptx_bits"
python3 -IB "$f/generate.py" gen
flags="-std=c++17 -O3 -lineinfo -gencode arch=compute_121a,code=sm_121a"
for v in shorts fields invalid dynamic native unopt sweep sweep_native; do mkdir "$v"; done
nvcc $flags "$f/shorts.cu" -o shorts/run
nvcc $flags -Igen "$f/fields.cu" -o fields/run
nvcc $flags -Igen -DPROBE_INVALID "$f/fields.cu" -o invalid/run
nvcc $flags "$f/offset.cu" -o dynamic/run
nvcc $flags -DMEASURE_NATIVE "$f/offset.cu" -o native/run
nvcc $flags -Xptxas=-O0 "$f/offset.cu" -o unopt/run
nvcc $flags "$f/sweep.cu" -o sweep/run
nvcc $flags -DMEASURE_NATIVE "$f/sweep.cu" -o sweep_native/run
~~~

In the scheduled job, from that same directory, run the following block.

~~~sh
set -eu
for v in shorts fields invalid dynamic native unopt sweep sweep_native; do
  (cd "$v" && ./run && sha256sum ./*.out)
done
~~~

On the CPU run the independent diagnostic and compare the builds.

~~~sh
set -eu
f="$SRC/tests/ptx_bits"
python3 -IB "$f/diagnose.py" fields invalid
c++ -std=c++17 -O2 -Igen "$f/oracle.cpp" -o oracle
(cd fields && ../oracle)
for ext in in out; do
  cmp dynamic/offset.$ext native/offset.$ext
  cmp dynamic/offset.$ext unopt/offset.$ext
done
cmp sweep/sweep.out sweep_native/sweep.out
cuobjdump -sass dynamic/run > dynamic.sass
~~~
