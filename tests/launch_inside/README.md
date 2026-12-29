# A launch inside a launch

CPU test for `emu::run_grid` and `cudaLaunchKernelEx` while a grid of the same host thread is running. It is synthetic and says nothing about a device.

Both launches would share the lanes, the scheduler and the shared memory. So the inner one is refused, before it changes anything and before its own arguments are looked at.

## `source.py`

It reads the text of the launcher and builds and runs nothing: the check must be the first statement in three places. It prints `3 places, 0 without the check at the start`. A launch
inside another one has no defined end without the check, so no program here makes one. On a tree without it `source.py` is the red test, and CTest does not start `launch_inside` then.

## `check.cpp`

Every run is a process of its own for at most 20 seconds. Its whole output and its exit code or signal are compared.

| Cases | What | How it ends |
|---:|---|---|
| 5 | three launches one behind the other, by both ways and with other sizes, in five warp orders | runs, 263 words are right, with the count of launches as a lane reads it and behind each launch |
| 5 | a launch on each of two host threads, both inside at once, and a lane of each starts one more on another host thread | runs, 325 words are right. Each host thread counts its own launch |
| 15 | the inner launch from three places, in five forms: `run_grid`, the same with half a warp, `cudaLaunchKernelEx`, the same without a configuration and with an empty grid | SIGABRT: a launch from inside a kernel |
| 2 | stand-ins, functions of the test: one changes the block and a shared byte, one runs the inner kernel | they are noticed |

| Place | The message names |
|---|---|
| a lane | block 1.0.0, thread 37 |
| a warp callback | block 1.0.0, thread 63 |
| the destructor of what the body of the launch before has captured: no current lane | block 0.0.0, thread 0, as the next launch has begun |

At each stop these are as before: the current lane with its context, state, function, operands and barrier, the context of the scheduler, the block, the sizes, the random state, the count
of launches, the shared memory with the bytes behind it, and the 64 words of the first block. The inner kernel has not run.

It prints `27 cases, 0 not as declared`.

The fibers, the scratch notes and the barriers are inside the library, so the test does not see them. The check comes before the first line that changes them.
