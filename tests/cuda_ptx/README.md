# The functions of `<cuda/ptx>`

[docs/INLINE_PTX.md](../../docs/INLINE_PTX.md#cudaptx-of-cuda) says how to use them. `check.py` has six parts:

| Part | What it holds |
|---|---|
| `header` | [replay.cu](replay.cu) with CUDA's own header behind `nvcc.h`: 52 of its functions in three kernels. Bulk copies in both directions, a reduction, barriers with a state in C++, tiles by a map that is a parameter and by one that the kernel changes, rows of a matrix, and a cluster with a multicast, `st_async` and `red_async`. 65,792 bytes equal to a GB10, and two changes that must show. Only with `-DCUDA_EMULATOR_LIBCUDACXX=` and the toolkit's `include/cccl` |
| `plain` | [plain.cu](plain.cu), the simple statements as `asm`: loads and stores of 1 to 32 bytes with each of the 24 ways to name a cache, `barrier.cluster`, `fence`, `elect.sync` the special registers and arrivals that do not end a phase, and lanes that end by `exit`, with clusters of one, two and four blocks. 1,050,624 bytes equal to a GB10 |
| `clusters` | [clusters.cu](clusters.cu): clusters that take the work of those that have not started, by `clusterlaunchcontrol`, in five grids with one, two and four blocks in a cluster. Which cluster takes what is open, and the sums are not: all work is done once. On a GB10 96 of 300 to 720 blocks ran, in the emulator 1 to 8. And the queries of 65,536 drawn answers. 2,105,952 bytes equal to a GB10 |
| `layouts` | [layouts.cu](layouts.cu), barriers of `layout::v0` and `layout::v1` side by side: 256 drawn walks through each, of arrivals, lanes that drop out, bytes expected and complete, with the states and 12 to 21 waits after each step. And 64 lanes at one barrier with bulk copies and `cp.async`. The two layouts gave the same but for `mbarrier.check_layout`. 2,162,688 bytes equal to a GB10 |
| `faults` | Seven changes of `plain`, `clusters` and `layouts` that must show |
| `statements` | [statements.txt](statements.txt): the 1,170 statements of the header that `ptxas` 13.5 takes for an `sm_121a`, with the kinds of their operands (a capital letter is written). `+` is taken by the translator, `-` refused |

`header`, `plain`, `clusters` and `layouts` run in three orders of the blocks. One GB10 (`sm_121a`, CUDA 13.5) gave the four digests in `check.py` on 29 December 2026, twice the same:

```sh
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a replay.cu -o replay -lcuda && ./replay header.out
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a plain.cu -o plain -lcuda && ./plain plain.out
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a clusters.cu -o clusters -lcuda && ./clusters clusters.out
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a layouts.cu -o layouts -lcuda && ./layouts layouts.out
sha256sum header.out plain.out clusters.out layouts.out
```

Not compared: what a cache keeps, time, and the clocks beyond that they go up.
