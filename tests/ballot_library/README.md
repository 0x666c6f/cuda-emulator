# The votes and the shuffles of a program and its shared library

The scheduler tells what a lane is at by the address of the exchange function. These functions were inline, so a shared library with hidden names, or one linked with `-Bsymbolic`, had copies with addresses of their own. A warp with
some lanes at the program's vote or shuffle and some at the same one of the library then stopped with `the lanes of a warp are at different instructions`. Now the seven, of the ballot, any, all and the xor, up, indexed and down shuffle,
are in the built library, as `emu::yield` and `emu::B` are, and each has one address.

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

It installs the emulator, and builds the consumer with the installed package alone: a library with shown names, with hidden ones, and with `-Bsymbolic`, each with the race check and without, and two programs for each. In the library
the seven functions must be undefined, and the program must have them.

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
| 3 | an xor, up or down shuffle of both sides with two offsets | stops: the lanes disagree |
| 12 | a lane writes, each of the six on both sides, a lane reads, without `__syncwarp` and with it | the first stops with the race check, else they run |

```sh
python3 -IB tests/ballot_library/check.py --faults
```

`--faults` also reads the text of an emulator without the check for a running lane, which must be refused, and builds four copies with a fault that is safe to run. Wrong cases, the same with the race check and without:

| Fault | `ballots`: shown, hidden, `-Bsymbolic` | `operations`: the same |
|---|---|---|
| the ballot's function is inline again | 0, 7, 7 | 0, 0, 0 |
| the functions of the six are local to each library again | 0, 0, 0 | 0, 20, 20 |
| any and all have the ballot's function | 8, 8, 8 | 17, 17, 17 |
| down has the function of up | 0, 0, 0 | 10, 10, 10 |

## Limits

- `ldmatrix` and `mma` still have inline functions: with hidden names or `-Bsymbolic` a warp that meets at both copies of one stops. All lanes at the same copy run.
- Objects of older headers in the program itself work with this library. A shared library built with older headers keeps its copy: build it again. New headers with an older built library do not link.
- Two copies of the emulator in one process are not supported. The installed archive is for programs: a shared library does not link with it.
- What the [scope page](../../docs/CUDA_SCOPE.md#opt-in-race-check-for-shared-memory) says of kernel code in a shared library and the race check stays: a race there can go unseen.

These are CPU checks and say nothing about a device's order or time.
