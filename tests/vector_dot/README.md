# CUDA vector dot products

Use `integer.h` with `CUDA_EMU_ENABLE_VECTORS`. The overloads follow the
CUDA 13.5 signatures in `sm_61_intrinsics.h`.

| Function | Signed arguments and result | Unsigned arguments and result |
| --- | --- | --- |
| `__dp4a` | `(char4, char4, int) → int` | `(uchar4, uchar4, unsigned int) → unsigned int` |
| `__dp2a_lo`, `__dp2a_hi` | `(short2, char4, int) → int` | `(ushort2, uchar4, unsigned int) → unsigned int` |

The four byte members of `__dp4a` are paired in member order. The two
short members of `__dp2a_lo` pair with the byte vector's `x,y` members.
The high form uses its `z,w` members. All sums include the accumulator
and produce the low 32 bits.

`ctest -R '^vector_dot$'` checks the six signatures at compile time. The
test compares 1,924,584 output words with independent scalar arithmetic and
a SHA-256 from CUDA 13.5 on a GB10. It exercises every byte pair separately
at each lane position, both DP2A halves with a distinct byte in the other
half, signed and unsigned boundaries, accumulator wrap, and random vectors.

To reproduce the GB10 comparison on Spark A, build the test with CMake and
compile the CUDA probe with CUDA 13.5. Run the device executable through
`gpuq` with a fresh output file.

```sh
python3 -IB tests/vector_dot/check.py --write-input build/vector-dot.in
nvcc -std=c++17 -O3 -arch=sm_121a tests/vector_dot/device.cu -o build/vector-dot-gpu
gpuq run --class gate --owner "$USER" --name vector-dot -- sh -ec '
  set -C
  build/vector-dot-gpu < build/vector-dot.in > build/vector-dot.out
'
python3 -IB tests/vector_dot/check.py --capture build/vector-dot.out
build/vector_dot < build/vector-dot.in | cmp - build/vector-dot.out
```
