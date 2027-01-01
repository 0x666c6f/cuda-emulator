# Kernels of PTX modules

[docs/PTX_MODULES.md](../../docs/PTX_MODULES.md) says how a program uses them.

| Part | Holds |
|---|---|
| `forms` | 483 kernels of one instruction or a few (`forms.py` writes them): arithmetic, comparisons, conversions, carries, 128 bits, memory in every space and width, loops, tables of branches, predicates, functions and their addresses, and 79 sequences and 60 random ones where a `mul` and an `add` may become one operation. Each runs on 4,864 triples of 64 bits: all pairs of 58 numbers with zeros, NaNs, infinities, subnormal numbers and the limits of integers, and random ones. `forms.gb10.txt` has a digest of each result |
| `launch` | the module of `module.cu` as nvcc 13.5 makes it with no option but the architecture (`module.ptx`), run by `launch.cpp`: functions of `<math.h>`, sums of products that nvcc makes one rounding of, structures by value, virtual methods, recursion, `printf` and `malloc` in a kernel, variables of the module, one of them managed, WMMA, lanes that have ended, barriers of half a block, a texture, cooperative launches with `cooperative_groups.h`, clusters, and launches that are refused. lanes that run together on several ways of a branch, `launch.gb10.txt` has the 52 lines, for both orders of the blocks here |
| `ahead` | the same, with the C++ made before the program and linked with it |
| `faults` | five wrong changes of the translator and of its helpers each show in the instructions that they touch, and in no other |
| `stops` | a kernel that comes to an instruction that is not there, to an address that is no multiple of its size, to an index outside of a table or to a place outside of the shared memory stops with the reason |

The files of the GB10, each twice with the same bytes. Its driver of 580 does not take the PTX of 13.5 (error 222), so `ptxas` of the toolkit makes the module:

    python3 tests/ptx_modules/forms.py > forms.ptx
    nvcc -ptx -arch=sm_121a tests/ptx_modules/module.cu -o module.ptx
    ptxas -m64 -arch=sm_121a forms.ptx -o forms.cubin && ptxas -m64 -arch=sm_121a module.ptx -o module.cubin
    nvcc -std=c++20 tests/ptx_modules/run.cpp -lcuda -o run && ./run forms.cubin
    nvcc -std=c++20 tests/ptx_modules/launch.cpp -lcuda -o launch && ./launch module.cubin

What the GB10 showed:

- `mul` and `add` without a rounding mode are one operation where [`ptxas` makes one of them](../../docs/PTX_MODULES.md#a--b--c).
- A division by zero gives all ones, and so does its rest, in every width and also with a sign.
- `neg.f32` and `abs.f32` of a NaN give 7FFFFFFF. Those of `f64` keep its sign and its bits and make it quiet.
- `cvt.rzi.s16.f64` and `u16` of a NaN give 0x8000, and of an `f32` NaN 0.
- Which of two different NaNs comes out of an `f64` sum depends on the order that `ptxas` gives the operands, so the kernels skip these triples.
- Votes, matches, reductions and shuffles of a mask leave out lanes that have ended and those that a block of 100 threads does not have.
- `printf` gives the number of its arguments. A width that is an argument (`%*d`) is not known: the text comes out as it stands, and the call gives 0.
- A cooperative launch puts the address of 16 bytes into `%envreg1` and `%envreg2`: 16, a counter that starts at 0, and 8 more. Before the first cooperative launch of a program the address is null, so `this_grid().is_valid()` is false. Afterwards a launch that is not cooperative gets the old address too. The emulator gives null there, as the documentation says.
