# Atomic XOR, the add of 64 bits, and memory fences

CPU tests of the functions behind `CUDA_EMU_ATOMIC_XOR_U32`, `CUDA_EMU_ATOMIC_XOR_U64`, `CUDA_EMU_ATOMIC_ADD_U64` and `CUDA_EMU_THREADFENCE`. They are synthetic and say nothing about a device: not how it orders
memory, and not that a fence is where it has to be.

Every case is a process of its own for at most 20 seconds. Its output and how it ends are compared.

## `check.cpp`: 86 cases

| Cases | What |
|---:|---|
| 3 | literal words for each atomic, in global and in shared memory, with a carry into the upper half and a sum that wraps. The neighbours stay |
| 9 | 128 lanes of two blocks on one word with three seeds. Each lane gets the word that the lane before it left |
| 6 | a checksum in the shape of a streaming reader, in one and three blocks: the XOR of the even words and a sum of the odd ones over 2³² |
| 15 | CRC32C, one 32-bit word for each thread: the four messages of 32 bytes of [RFC 3720, B.4](https://www.rfc-editor.org/rfc/rfc3720#appendix-B.4), and 3,108 bytes against a serial loop |
| 44 | what the atomics refuse: the host, a callback of the scheduler, null, each wrong offset, the end of the shared memory and registered weights. The words next to these limits work |
| 9 | each fence by the host and in a callback, which stop, and by some lanes only, where no other lane runs before the caller goes on |

A value of another type must not compile. `static_assert` looks at that.

## `races.cpp`: 23 cases with three seeds

It links the race check, at `-O0` and `-O3`. Atomics on the same object do not race. An atomic races with a load or a store of any byte of its word, and with an atomic on a half of it, unless a barrier orders the two.
An atomic does not order other words, and neither does a fence alone. What the two order together is in [race_fence](../race_fence/README.md).

## `falsify.py`

`python3 -IB tests/atomics_fence/falsify.py` builds the tests with the emulator as it is, and with 17 copies that have one fault each. Each copy must have its own number of wrong cases. CTest does not run it.
