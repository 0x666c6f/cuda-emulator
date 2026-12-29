# The engine's ring kernel, with its blocks side by side

`k07_ring.cu` of [Sparkplug](https://github.com/0x666c6f/sparkplug) passes 24 places of a buffer around between its blocks. A block takes items from a queue. One kind of item fills a place, another empties it, and each waits on counts that other blocks raise.

An item waits for earlier items only. So one block at a time ends too, but the first block then does every item in order, and no wait ever has to look twice. This check runs the kernel with 2, 5 and 48
[blocks side by side](../../docs/CUDA_SCOPE.md#blocks-side-by-side) and compares every word.

```sh
python3 -IB tests/k07_ring/check.py SPARKPLUG [JOBS]
```

`SPARKPLUG` is a checkout of the engine: the kernel is read from there and is not in this repository, so CTest does not run it. It needs GNU C++17 and Python 3, takes one to three minutes with 14 jobs, and each run with 48 blocks needs up to 4 GB of
address space for the stacks.

## What runs

The text of the kernel is taken as it is, but for its one inline PTX statement: a `cp.async` of 16 bytes with a cache hint becomes the same copy without the hint. The five functions it uses from the engine's headers are taken from there too. The ones that are
inline PTX there (the FP16 `mma`, the copies of four bytes, and their commit and wait) are the emulator's, in [host.h](host.h). The launcher of the engine is not used: [launch.cpp](launch.cpp) makes the arguments, 48 blocks of 768 threads, 322 routes of 49 experts
in 50 chunks, so more than two laps of the ring.

**Pauses:** the turns of the blocks are even, and then few waits look twice. So at some block barriers, drawn from the seed, thread 0 of a block stays behind and passes its turns on.

## What is checked

| Run | What must be right |
|---|---|
| one block at a time, two block orders | the reference. Every sum is finite, 4,096 values behind the ring and behind the output are untouched, and the ring's state is zero again |
| 2, 5 and 48 blocks side by side, three block orders each | the same words, and at least one wait looked again |
| a reader that waits for one writer less, and a writer that waits for one reader less | the same words with one block at a time, so that run does not find the fault. Other words with 48 blocks, with each of two seeds |
| a first lap that waits for readers to come, with 2, 5 and 48 blocks | stops: `no block of the launch ended within the limit of turns` |

With 5 blocks the second of these faults gave the right words in both runs that were tried: a reader has to be some 260 items behind. So a pass with few blocks says little.

## Limits

- The reference is the kernel itself, one block at a time. A fault in its arithmetic is in both and is not found here.
- Fences change no value on the emulator, so a missing one is not found. The race check does not follow blocks side by side.
- The turns are drawn. They are no claim about a device's order, time or memory, and no proof that the ring cannot block.
- Kernel with SHA-256 `0a5d51827f1a908b…`, in the engine's commit `e338f5f8`. The check prints the hash of the one it reads.
