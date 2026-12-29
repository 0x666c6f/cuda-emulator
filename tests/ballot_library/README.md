# The votes, the shuffles, the row load and the matrix products of a program and its shared library

The scheduler tells what a lane is at by the address of the exchange function. These functions were inline, so a shared library with hidden names, or one linked with `-Bsymbolic`, had copies with addresses of their own. A warp with
some lanes at the program's vote or shuffle and some at the same one of the library then stopped with `the lanes of a warp are at different instructions`. And when all lanes loaded rows with `emu::ldmatrix_x4` of such a library, the race
check did not know the load and reported no race of its rows. Now the functions of the ballot, any, all, the xor, up, indexed and down shuffle, the row load, `emu::mma_fp16`, `emu::mma_gb10::bf16`, the three integer products, the three of `mma_exact.h`, and of
`emu::mma_gb10::e4m3` and `p1::mma_mxf4_fragments` with each of their 128 and 32 selectors, are in the built library, as `emu::yield` and `emu::B` are, and each has one address.

## How to build a shared library with kernels

The emulator is linked into the program alone. The library takes only what it needs to compile, as in [the consumer](consumer/CMakeLists.txt):

```cmake
add_library(kernels SHARED kernels.cpp)
target_compile_features(kernels PRIVATE cxx_std_17)
target_include_directories(kernels PRIVATE $<TARGET_PROPERTY:cuda_emulator::sim,INTERFACE_INCLUDE_DIRECTORIES>)
target_compile_options(kernels PRIVATE $<TARGET_PROPERTY:cuda_emulator::sim,INTERFACE_COMPILE_OPTIONS>)
add_executable(program main.cpp)
target_link_libraries(program PRIVATE kernels cuda_emulator::cuda_emulator)
```

A program that opens the library with `dlopen` needs `ENABLE_EXPORTS ON`. Without it `dlopen` fails and names a missing symbol.

## Tests

Some cases call where no lane runs. So `check.py` first runs the [source check](../vote_lane/README.md) of the emulator, and builds nothing if that fails. CTest does the same with its fixture.

It installs the emulator, and builds the consumer with the installed package alone: a library with shown names, with hidden ones, and with `-Bsymbolic`, each with the race check and without, and seven programs for each. In the library
these 176 functions must be undefined, and the program must have them.

`ballots_*` has the ballot with an `int` and the one of API 1 on both sides, and 19 cases:

| Cases | What | How it ends |
|---:|---|---|
| 5 | 12 rounds in five warp orders: each ballot alone, all four in one warp, and one lane at another one than the rest. With 1.5f, and with 0.5f, which gives a bit only from lanes whose ballot has a `bool` | 3,072 words are right |
| 8 | one lane at the `__any_sync` of the program or of the library, the others at one of the four ballots | stops: different instructions |
| 4 | each ballot on the host | stops: no running lane |
| 2 | a lane writes, the four ballots, a lane reads, without `__syncwarp` and with it | the first stops with the race check, else they run |

`operations_*` has the six others on both sides, the shuffles with `int`, `unsigned` and `float`, and 118 cases:

| Cases | What | How it ends |
|---:|---|---|
| 5 | each of the six, with five sets of lanes that call the library's, in five warp orders | 34,560 words are right. The floats are NaN with a payload |
| 84 | one lane at another of the six or the ballot than the rest, and on the other side | stops: different instructions |
| 14 | each of the library's with a part of the mask, and on the host | stops with the message it has in a program |
| 3 | an xor, up or down shuffle of both sides with two offsets | runs: each lane has its own |
| 12 | a lane writes, each of the six on both sides, a lane reads, without `__syncwarp` and with it | the first stops with the race check, else they run |

`rows_*` has the row load on both sides, and 58 cases. All rows are in shared memory, aligned, and written before:

| Cases | What | How it ends |
|---:|---|---|
| 5 | five sets of lanes that call the library's, and four ways to give rows: each its own, a permutation, one for all, one for two lanes; in five warp orders | 10,240 words are right |
| 15 | the same sets, and a row that two lanes give and one of them stores into: in the program before the load, in the library before it, and behind it | with the race check it stops and names the row load and the store, else 128 words are right |
| 10 | the same with `__syncwarp` between, and each lane with a store into the row it gives | 128 words are right |
| 28 | one lane at the row load and the others at a vote or a shuffle of the other side, and the reverse | stops: different instructions |

`products_*` has the FP16 and the BF16 product with K = 16 on both sides, and 93 cases. Every operand is a finite number:

| Cases | What | How it ends |
|---:|---|---|
| 5 | five sets of lanes that call the library's, a sum in which nothing is lost and one beside 2^25, where addends and sum are cut off, in five warp orders. The words are worked out in whole numbers | 10,240 words are right |
| 68 | one lane at a product and the others at a vote, a shuffle or the row load of the other side, and the reverse; and FP16 against BF16 | stops: different instructions |
| 20 | the five sets: a lane stores, a product, a lane reads, without `__syncwarp` and with it | the first stops with the race check, else they run |

`scaled_*` has the E4M3 and the MXFP4 product on both sides with every selector, and 270 cases. Every operand is finite, and the scale bytes that a selector does not name hold another scale:

| Cases | What | How it ends |
|---:|---|---|
| 50 | each product, five sets of lanes that call the library's, five warp orders. All 128 selectors of E4M3; all 32 of MXFP4 with both roundings, with a small C and with 2^24, where the roundings differ. Worked out in whole numbers | 32,768 words each are right |
| 160 | one lane at each selector and the others of the warp at the next one, on the other side | stops: different instructions |
| 52 | one lane at a product and the others at the other one, FP16, BF16, any, xor, the ballot or the row load of the other side, and the reverse | stops: different instructions |
| 8 | a lane stores, a product, a lane reads, without `__syncwarp` and with it | the first stops with the race check, else they run |

`exacts_*` has the products of s8 with s8, u8 with s8 and u4 with s4 and the three of `mma_exact.h` on both sides, and 125 cases:

| Cases | What | How it ends |
|---:|---|---|
| 5 | each product, five sets of lanes that call the library's, five warp orders. The words are worked out in whole numbers | 15,360 words are right |
| 84 | one lane at a product and the others at another one, at FP16 or at the ballot of the other side | stops: different instructions |
| 24 | each on the host and in a callback, with a null pointer for each operand | stops: no running lane |
| 12 | a lane stores, a product with the odd lanes in the library, a lane reads, without `__syncwarp` and with it | the first stops with the race check, else they run |

`owner_*` asks whose `p1::emu_rounding` an MXFP4 product takes, and has 13 cases. The [scope page](../../docs/CUDA_SCOPE.md#the-mxfp4-mma-needs-a-definition-from-you) asks for one definition in the program. Here the library
has a second one. With shown names the two are one variable. With hidden names or `-Bsymbolic` they are two:

| Lanes | How it ends |
|---|---|
| all of one side | the rounding of that side |
| of both, with the same rounding | that rounding |
| of both, with two roundings | stops: `the lanes of an MXFP4 mma disagree on the rounding` |

CTest runs it as three tests. `ballot_library_package` installs the package, and fails if the two others do not have each of the 42 programs once. `ballot_library_cuda_emulator` and `ballot_library_races` then build and run 21 programs each at the same time, without the race check and with it. Together they print the lines of `check.py` without options. They refuse a package of other sources.

All compiles use `CMAKE_CXX_COMPILER_LAUNCHER` of the build, if it is set. The package has the same path each time, so a compiler cache has the 71 compiled files of the test again when their sources are as before. The programs always run.

```sh
python3 -IB tests/ballot_library/check.py --faults
```

With `--shard cuda_emulator` or `--shard races` it is half of the programs of each fault.

`--faults` also reads the text of an emulator without the check for a running lane, which must be refused, and builds 15 copies with a fault that is safe to run. Wrong cases with shown names, hidden ones and `-Bsymbolic`. For all but `rows` they
are the same with the race check:

| Fault | `ballots` | `operations` | `rows` | `rows` with the race check | `products` | `scaled` | `exacts` | `owner` |
|---|---|---|---|---|---|---|---|---|
| the ballot's function is inline again | 0, 7, 7 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| the functions of the six are local to each library again | 0, 0, 0 | 0, 20, 20 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| any and all have the ballot's function | 8, 8, 8 | 17, 17, 17 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| down has the function of up | 0, 0, 0 | 10, 10, 10 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| the row load's function is inline again | 0, 0, 0 | 0, 0, 0 | 0, 20, 20 | 0, 23, 23 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| the scheduler does not tell the race check of the rows | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 15, 15, 15 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| the row load takes words of another row | 0, 0, 0 | 0, 0, 0 | 30, 30, 30 | 15, 15, 15 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| the products' functions are instantiated in each library again | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 17, 17 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| BF16 has the function of FP16 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 9, 9, 9 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| the products take another column of B | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 5, 5, 5 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| the scaled products' functions are local to each library again | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 34, 34 | 0, 0, 0 | 0, 4, 4 |
| the integer and the exact products' functions are local to each library again | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 17, 17 | 0, 0, 0 |
| u8 with s8 has the function of s8 with s8 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 9, 9, 9 | 0, 0, 0 |
| a call does not bring its rounding | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 25, 25, 25 | 0, 0, 0 | 6, 7, 7 |
| four selectors of E4M3 have one function | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 | 121, 121, 121 | 0, 0, 0 | 0, 0, 0 |

## Limits

- `emu::mma_k16` with an E and M of your own still has a function in each library: with hidden names or `-Bsymbolic` a warp that meets at both copies stops. All lanes at the same copy run.
- Objects of older headers in the program itself work with this library. An MXFP4 product of theirs and a new one are two instructions, because the old one does not bring its rounding. A shared library built with older headers keeps its copy: build it again. New headers with an older built library do not link.
- Two copies of the emulator in one process are not supported. The installed archive is for programs: a shared library does not link with it.
- What the [scope page](../../docs/CUDA_SCOPE.md#opt-in-race-check-for-shared-memory) says of kernel code in a shared library and the race check stays: a race of its own loads and stores can go unseen, as when it is built without the options of the race check. The rows are looked at by the program's emulator.

These are CPU checks and say nothing about a device's order or time.
