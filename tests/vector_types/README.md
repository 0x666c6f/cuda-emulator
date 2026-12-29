# Vector types and their `make_` functions

All 58 vector types of CUDA 13.5 and `dim3`, from `include/vector_types.h` and `include/vector_functions.h`. `cases.h` is compiled
twice: against the emulator in `check.cpp`, and by nvcc against CUDA's own headers in `device.cu`. In both, `static_assert` holds each
function to its exact type, and each struct to the type of its members, its size and its alignment.

`golden.txt` is what a GB10 answered, a line for each type: size, alignment, the places of the members, the layout of a struct that has the
type between two chars, and a SHA-256 of the bytes from 4,096 calls. The first 320 inputs are zeros, the ends of the integers, subnormals, infinities
and quiet and signaling NaNs with payloads. The others are random words.

`vector_types_switches` shows that no name is there without `CUDA_EMU_ENABLE_VECTORS`, that a caller's own types stay, and that five faults
each change the answers of one type: two alignments, two members that change places, an addition of zero that makes a NaN quiet, and a `dim3` that forgets z.

```sh
cmake -S . -B build && cmake --build build --target vector_types
ctest --test-dir build -R '^vector_types' --output-on-failure --no-tests=error
```

With a CUDA toolkit and a GPU:

```sh
nvcc -w -std=c++17 -O3 -arch=sm_121a tests/vector_types/device.cu -o gpu
./gpu 4096 > answers && python3 -IB tests/vector_types/check.py --freeze answers > tests/vector_types/golden.txt
```
