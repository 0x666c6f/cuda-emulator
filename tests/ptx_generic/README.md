# Atomics, loads and stores at generic addresses

`atom` and `red` with an order or a scope, and `ld` and `st` plain, `.volatile`, `.mmio` or with an order, at an address that can be in global or in shared memory. `cuda::atomic` is made of them. The operation of an atomic can stand before its order or behind:
`atom.add.acq_rel.cluster.u32` and `atom.acq_rel.cluster.add.u32` are the same.

| Part | What it holds |
|---|---|
| `replay` | [forms.py](forms.py) writes a program of all 2,242 names, 2,440 instructions with those that load into a wider register or store from one. Each runs on 256 pairs of 16 numbers, among them zeros, NaNs, infinities and subnormal numbers, in global and in shared memory. What the instruction gave and what the word was then are the bytes of a GB10 |
| `faults` | Three changes: a sum that keeps subnormal numbers, a load that loses the sign, a store of the wrong half. The kinds that they touch differ, and no other |
| `stops` | [order.cu](order.cu): five mistakes, and a message between two warps that the race check takes with a release and refuses with a relaxed store |

**The names** are all that `ptxas` of CUDA 13.5 takes for `sm_121a`, without the atomics that have neither an order nor a scope. `check.py names PTXAS` asked it about 23,940 names that the grammar could have.

**A GB10 gives the same bytes in all orders and scopes** of one operation, so [gb10.txt](gb10.txt) has one line for each of the 194 kinds, with the number of its names. A sum of FP32 numbers takes subnormal ones as zeros in global memory and not in shared memory.

```sh
for part in 0 1 2 3; do
  python3 -IB forms.py $part 4 > forms$part.cu && nvcc -O1 -std=c++17 -gencode arch=compute_121a,code=sm_121a forms$part.cu -o forms$part && ./forms$part > out$part
done
python3 -IB check.py digests out0 out1 out2 out3 > gb10.txt
```
