# Unsigned atomic OR

Enable the operation with `SPARKPLUG_EMU_ATOMIC_OR_U32` before including
`cuda_builtins.h`. Run the following from the emulator root with GNU C++17.
Use a fresh build directory.

```sh
python3 -IB tests/atomic_or/falsify.py
cmake -S . -B build-or -DCMAKE_BUILD_TYPE=Release
cmake --build build-or --target atomic_or_u32 --parallel 1
ctest --test-dir build-or -R '^(reject_)?atomic_or_' --output-on-failure --no-tests=error
```

The scalar case starts at `40000002`. Applying `80000005` twice, zero, then
all ones must return `40000002`, `c0000007`, `c0000007`, `c0000007` and end
at `ffffffff`. Each store is checked too. Private copies that skip the store
or return the new value must fail at step 0. XOR must fail on the repeated
mask at step 1.

The grid case replays the observed lane order using ordinary bitwise OR.
It checks each old global and shared word across two blocks of 64 threads
and three seeds, including repeated bits and adjacent global guards.
Five negative cases check the specific abort messages for calls outside
a fiber, null and unaligned pointers, shared guard access and read-only weights.
These checks cover CPU behavior only. They do not model GPU memory ordering.
