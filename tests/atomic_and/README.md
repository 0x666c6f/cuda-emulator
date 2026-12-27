# Unsigned atomic AND

Define `SPARKPLUG_EMU_ATOMIC_AND_U32` before including `cuda_builtins.h`.
Run the focused checks from the emulator root with GNU C++17 and a fresh build directory.

```sh
python3 -IB tests/atomic_and/falsify.py
cmake -S . -B build-and -DCMAKE_BUILD_TYPE=Release
cmake --build build-and --target atomic_and_u32 --parallel 1
ctest --test-dir build-and -R '^(reject_)?atomic_and_' --output-on-failure --no-tests=error
```

The scalar case uses the K13 screen mask `fffffffe` on `80000007`. The first
call must return `80000007` and store `80000006`. Repeating it must preserve
that word. The remaining masks keep every bit, clear the high bit, clear
every bit and leave zero unchanged. Each return and store has a literal
expected value. In private copies, omitting the store and returning the
updated word must fail at step 0. Toggling cleared bits must fail at step 1.

The grid case records the actual lane order for two blocks of 64 threads
across three seeds. It tracks the union of cleared bits to check each old
word. The final global word must be `ff0000fe`, and the shared word in
each block must be `00000007`. Both have adjacent guards.

Six cases require specific abort diagnostics for a call outside a fiber,
null and misaligned pointers, shared guard access, a read-only word and a
word with just its last byte registered read-only. This is a CPU primitive
test. It does not launch K13 or establish device memory ordering.
