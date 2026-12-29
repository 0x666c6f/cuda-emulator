# Warp matrices and small instructions of memory, as inline PTX

[docs/INLINE_PTX.md](../../docs/INLINE_PTX.md#warp-matrices) says what the translator takes. `check.py` has six parts:

| Part | What it holds |
|---|---|
| `wmma` | The program that [make.py](make.py) writes: each of the 138 `wmma.mma` that `ptxas` 13.5 takes for an `sm_121a`, with every pair of layouts, and FP64 with each rounding. Its loads and its store go through global memory, shared memory and generic addresses in turn, with a stride and without. 16 cases each, half of them with subnormal numbers, infinities, NaNs or integers at their ends. The registers of all four fragments and the bytes of D with what lies between its lines: 13,565,952 bytes equal to a GB10 |
| `memory` | [memory.cu](memory.cu): `st.bulk` at 128 places and sizes, `applypriority` and `discard`, and 256 drawn chains of changes to the allocation class and the address of a tensor map, each with a tile through the map in the end. 294,912 bytes equal to a GB10 |
| `faults` | Nine changes of the two that must show |
| `names` | [fragments.txt](fragments.txt), how many registers `ptxas` takes for each load and store. All 616 combinations of use, layout, shape and type: 122 are there, and the others are refused |
| `stops` | 11 statements that must stop, each with its words, 16 that are refused, and two that run |
| `races` | A store of one warp and a load of another: a race without a barrier between them, and none with it |

`wmma` and `memory` run in three orders of the blocks. One GB10 (`sm_121a`, CUDA 13.5) gave the two digests in `check.py` on 29 December 2026, twice the same:

```sh
python3 -IB make.py > wmma.cu
for part in wmma memory; do
  nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a $part.cu -o $part -lcuda && ./$part $part.out && sha256sum $part.out
done
```

What else was seen on it: `st.bulk` at an address that is not a multiple of 8 stops with error 716, and of a size that is not one it leaves out the rest. PTX leaves that open, and the emulator stops at both.
What the 128 bytes of a `discard` hold before the next write is open too: the emulator puts 0xA5 there.
