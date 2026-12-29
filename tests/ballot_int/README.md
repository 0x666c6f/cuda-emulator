# The ballot with an int for its predicate

CUDA declares `unsigned __ballot_sync(unsigned mask, int pred)`: `sm_30_intrinsics.h` of CUDA 13.0.3 and of 13.5.1. API 1 of the emulator has a `bool` there, and keeps it. The two differ for a predicate that is
not zero and is zero as an `int`: CUDA gives no bit for 0.5f, and API 1 gives one.

Define `CUDA_EMU_ENABLE_BALLOT_INT` before the first include of `cuda_builtins.h` for CUDA's type. Better, give it to the whole program:

```cmake
target_compile_definitions(my_kernels PRIVATE CUDA_EMU_ENABLE_BALLOT_INT)
```

| Predicate | As an `int` | Bit with the switch | Bit in API 1 |
|---|---:|---|---|
| `0.5f` | 0 | no | yes |
| `-0.75f` | 0 | no | yes |
| the `double` just below 1 | 0 | no | yes |
| `1LL << 32` | 0 | no | yes |
| `0` | 0 | no | no |
| `-0.0f` | 0 | no | no |
| `false` | 0 | no | no |
| `1.5f` | 1 | yes | yes |
| `-1.0f` | -1 | yes | yes |
| `2147483520.0f` | 2147483520 | yes | yes |
| `(1LL << 32) + 2` | 2 | yes | yes |
| `INT_MIN` | -2147483648 | yes | yes |
| `256` | 256 | yes | yes |
| `0x80000000u` | -2147483648 | yes | yes |
| `true` | 1 | yes | yes |

Both are functions, so each argument is evaluated once, a comma needs no brackets, and the address can be taken. Mask, stops and scheduling are the same.

## Limits

- With the switch the address is a `uint32_t (*)(uint32_t, int)`, and a pointer as the predicate does not compile. Both are so in CUDA, and neither in API 1.
- A switch behind the first include stops the compiler at the next include of `cuda_builtins.h`. If there is none, the ballot stays the one of API 1 without a message.
- Files with the switch and without it can be in one program, and a warp can meet at ballots of both. But a template or an inline function in a header that both include, and that calls the ballot, would have two
  definitions: the program is then not valid, and the linker keeps one of them without a message.
- NaN and a `float` outside the range of an `int` have no defined conversion in C++. The tests use none. Write `p != 0` where you mean that: it is the same in CUDA, in API 1 and with the switch.
- As before, two ballots at different places in the source are not told apart. A call where no lane runs stops: see its [tests](../vote_lane/README.md).

## Tests

`check.cpp` has the switch and `default.cpp` has not. They are one program of 25 cases, each in a process of its own:

| Cases | What |
|---:|---|
| 5 | two blocks of three warps in five warp orders, the 15 predicates above, eight sets of lanes that say yes, both ballots: 5,760 words |
| 1 | mask and predicate are evaluated once, a comma, and calls by the address |
| 1 | half of a warp at the ballot of one file, half at the other: 0.5f gives `ffff0000` |
| 14 | both ballots stop on the host and for a mask without the lane, before the lane changes; for a lane with another mask than the others; and for a lane at the block barrier, `__any_sync` or `__syncwarp` |
| 4 | a lane that has ended, or that votes alone and then ends: the others go on without it |

It prints `25 cases, 0 not as declared`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target ballot_int api --parallel 1
ctest --test-dir build -R '^(ballot_int|api_and_abi)$' --output-on-failure --no-tests=error
python3 -IB tests/ballot_int/verify.py
```

`verify.py` also tries nine sources that must compile or must not, among them the list of API 1 with the switch and without it, and six copies of the header with one fault each. These are CPU checks and say nothing about a
device's order or time.
