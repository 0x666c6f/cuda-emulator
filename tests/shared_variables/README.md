# Copies, barriers and rows in `__shared__` variables

A kernel can keep its buffers and an mbarrier in `__shared__` variables with a size of their own, in place of the dynamic shared memory of the launch. `cub::DeviceMerge` does, and so do many samples.

| Part of [check.py](check.py) | What it holds |
|---|---|
| `replay` | The five kernels of [replay.cu](replay.cu) give the bytes of a GB10, in three orders of the blocks: `cp.async` of all sizes, waited for by group and by an mbarrier; `cp.async.bulk` into a variable, into dynamic shared memory and out again; `st.bulk` and `ldmatrix`; `wmma.load`, `wmma.mma` and `wmma.store`; a multicast to both blocks of a cluster |
| `faults` | Seven changes of the PTX, each of which must show |
| `stops` | [stops.cu](stops.cu): places outside of shared memory, a place that is not aligned, a barrier that something writes over, and the race check, which does not know such variables |

One GB10 (`sm_121a`, CUDA 13.5) gave [gb10.txt](gb10.txt) on 30 December 2026, twice the same. From this folder:

```sh
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a replay.cu -o replay
mkdir -p gb10 && for part in copies bulk rows fragments cluster; do ./replay $part gb10/$part; done
python3 -IB check.py digests gb10
```
