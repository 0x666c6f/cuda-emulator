# Launches in unchanged source

[docs/LAUNCH_SYNTAX.md](../../docs/LAUNCH_SYNTAX.md) says how a program is built, and `check.py` does the same.

| Part | What it holds |
|---|---|
| `replay` | [program.cu](program.cu) has 56 launches in the places and with the kernels that C++ allows, among them ten that fail, and prints the 43 lines of a GB10: a digest of the memory that the kernels wrote and the error. With the blocks in two orders, and once more with the translation of inline PTX behind it. [tiles.cu](tiles.cu) launches kernels of tiles, and [nested.cu](nested.cu) has kernels that launch kernels |
| `faults` | Four changes of the emulator, which must show |
| `refused` | Six sources that the tool does not take, with the place that it names, and text that it leaves alone |

One GB10 (`sm_121a`, CUDA 13.5) gave [gb10.txt](gb10.txt) on 30 December 2026, three times the same:

```sh
nvcc -O2 -std=c++17 -gencode arch=compute_121a,code=sm_121a program.cu -o program && ./program
nvcc -O2 -std=c++20 --enable-tile -gencode arch=compute_121a,code=sm_121a tiles.cu -o tiles && ./tiles
nvcc -O2 -std=c++17 -rdc=true -gencode arch=compute_121a,code=sm_121a nested.cu -o nested && ./nested
```

**Beyond the tests:** in all 177 `.cu` files of NVIDIA's public samples whose headers are there, the tool replaces every launch and the compiler finds nothing wrong with one.
