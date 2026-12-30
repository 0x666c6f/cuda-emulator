# `st.async` with a type, and the 64-bit additions of `red.async`

[ptx_bulk](../ptx_bulk/README.md) runs `st.async` as `.b32` and `.b64`, and `red.async` with operations of 32 bits. Here are the 17 other forms: `st.async` as `u32`, `s32`, `f32`, `u64`, `s64` and `f64`, one register or two, the first three with four as well, and `red.async.add` as `s64` and `u64`.

In [typed.cu](typed.cu) 32 lanes of each block send registers into the next of four blocks, eight rounds for each form. Half of the values are special ones: NaNs that signal, infinities, subnormal numbers, carries into the upper half. The barrier expects 16 bytes more than the lanes bring, so it must still be closed when all have sent, and open when the block brings the rest itself. The memory in front, behind and between is compared too: 356,864 bytes.

`check.py` compares an installed emulator that was moved, in three orders of the blocks, with [gb10.txt](gb10.txt) and with the rule in [cases.py](cases.py): the bits arrive as they are, whatever the type. Three planted faults must each show in the forms they concern and in no other. To make gb10.txt again, from this folder with a toolkit and a GB10:

```sh
mkdir out && python3 -IB cases.py out
nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a -Iout -I../ptx_bulk typed.cu -o out/typed -lcuda
out/typed out/values.bin out/typed.bin && python3 -IB check.py digests out/typed.bin
```
