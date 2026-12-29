# Some lanes of a warp

`__activemask()`, `__match_any_sync` on it as one of the engine's kernels has it, and `emu::ldmatrix_x2` for `ldmatrix.sync.aligned.m8n8.x2.shared.b16`. The [scope page](../../docs/CUDA_SCOPE.md#opt-in-active-lanes) says what is supported. `check.cpp` runs on the CPU.

`check.cpp` has 234 cases in four warp orders, each in a process of its own, with and without the race check:

| Cases | What |
|---|---|
| `__activemask()` | the whole warp, two places in the source, lanes that have ended, wait at the block barrier or come later, one lane alone, and before a shuffle of the warp. A loop that lanes leave one by one, for eight lengths |
| the histogram | eight lengths with 1, 3, 40 and 2,048 bins: the group of every lane against a plain count over the 32 lanes, and every bin against a plain count over all items |
| two matrices | every word of every lane, rows in another order, addresses that lanes 16 to 31 give and nobody reads, a row that is outside or not aligned, and `.x2` against `.x4` |
| the race check | the 16 rows are loads of the lanes that give them. A store to one is a race without a barrier, and one to the row that a later lane names is none. `__activemask()` orders no memory |

By the PTX documentation lanes 0 to 7 give the rows of the first matrix and 8 to 15 those of the second. Which lane gets which word is taken from `.x4`, whose first two matrices these are.

`device.cu` asks a GPU for that, and for some reductions and matches over the whole warp and two groups. On 29 December 2026 one GB10 (`sm_121`, CUDA 13.5) gave all 416 words as the rules in it say:

```sh
nvcc -std=c++17 -O3 -arch=sm_121 tests/partial_warp/device.cu -o device && ./device
```

`python3 -IB tests/partial_warp/falsify.py` builds copies of the emulator with one fault each. Each must have the named cases wrong. It also compiles host code, which has no `__CUDA_ARCH__`, and kernel code with one of its own. CTest does not run it.
