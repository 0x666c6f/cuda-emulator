# Different barriers of a block

CPU test of the opt-in [`emu::one_block_barrier`](../../docs/CUDA_SCOPE.md#one-barrier-for-a-block), with and without the race check. It is synthetic, and no device was asked.

`check.cpp` runs each kernel with and without the opt-in, in four warp orders: 101 cases, and 117 with the race check. Each is a process of its own.

| Kernels | Without | With the opt-in |
|---|---|---|
| two halves of a block that hand a buffer over, four warps with a barrier each, both behind block votes | stops | the right values |
| one lane of a warp, or every second one, at another barrier | stops | stops |
| a warp or a lane that has left, or a warp with one barrier fewer | stops | stops |
| a vote against a barrier, or against another vote | stops | stops |
| a race where no barrier is, or behind the one where the warps met | stops | stops |

More cases take the opt-in back, start another host thread, set it inside a kernel, and use it for [blocks side by side](../../docs/CUDA_SCOPE.md#blocks-side-by-side).

`python3 -IB tests/barrier_sites/falsify.py` builds nine copies of the emulator with one fault each. Each must have exactly the named cases wrong. CTest does not run it.
