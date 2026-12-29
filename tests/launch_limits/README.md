# The size of a launch

CPU test of the limits that `emu::run_grid` and `cudaLaunchKernelEx` have in common: a grid of 1 to 2147483647 x 65535 x 65535 blocks, and at most 1024 threads in a block. It is synthetic and says nothing about a
device.

Every run is a process of its own for at most 20 seconds, with one launch before the one that is looked at. Its whole output and its exit code or signal are compared.

| Cases | What | How it ends |
|---:|---|---|
| 42 | seven sizes over the limits: no block in x, y or z, 2147483648 in x, 65536 in y or z, a block of 1056 threads. By both ways, in three block orders | SIGABRT with the reason, the same by both ways. The count stays 1, the race check is not told, no thread runs |
| 70 | the same sizes with a second fault: a block of parts of a warp, too much shared memory, a region that is too small, an unknown block or warp order | `cudaLaunchKernelEx` tells the size. `emu::run_grid` tells the second fault, as it did before it had these limits |
| 4 | 4294967295 x 4294967295 x 2 blocks | too many blocks for the seeded order by `emu::run_grid` with a seed, else the grid is too large |
| 30 | the largest size of each axis, all three together with 1024 threads, and a block of 1024 threads | they start: the first thread is in the block that the order begins with, tells it, and ends the process |
| 6 | 3 x 2 x 4 blocks of 32 and of 1024 threads, first by one way and then by the other | each thread ran once by each way, both in the same order of blocks. The count and the starts go up by one each time |
| 2 | a thread that stops | the launch is counted |
| 14 | the seven sizes from a lane of a launch | a launch from inside a kernel, before the size |

It prints `168 cases, 0 not as declared`.

**No large grid is run through.** The body of every launch that is over a limit, or at one of the grid's, ends the process in its first thread. That also holds on a core without a limit, so this program is the
red test there: `168 cases, 22 not as declared`, the 21 sizes by `emu::run_grid` alone and the grid that is too large to count.
Only the launches from a lane need a core that refuses them. CTest starts the program behind [`launch_inside/source.py`](../launch_inside/source.py), which reads that from the text.

The race check is not linked. The program has a function in its place that counts how often the core tells it of a launch.

`python3 -IB tests/launch_limits/check.py` builds the core as it is and 15 copies with one fault each: each limit gone, each upper limit one step short, the launch counted or the race check told too early, and the
sizes told before what was told first until now. Each copy must have its own number of wrong cases.
