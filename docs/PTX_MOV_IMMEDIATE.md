# Immediate source lanes in PTX vector MOV

The translator accepts integer literal lanes and CUDA `"n"` integer
bindings in all four existing pack shapes. The first lane supplies the
least significant bits. Each integer uses the low bits of its lane width,
including negative literals and values beyond the lane range.

| Form | Source lanes | Registered source width |
| --- | ---: | ---: |
| `mov.b16` | 2 | 8 |
| `mov.b32` | 2 | 16 |
| `mov.b64` | 2 | 32 |
| `mov.b64` | 4 | 16 |

Two-lane `mov.b64` also accepts exact FP32 `0f` bit literals. An
observed native rejection of a mixed integer and FP32 literal vector
is preserved. A runtime register must have the proper width and be
initialized. The change applies only to pack source lanes. General
constant expressions and other floating literal spellings are outside
the supported subset.

Spark A gate 1188 verifies eight mixed and literal-only columns of
65,536 rows each. The four shapes agree between default and O0 ptxas.
CPU replay also checks a separate bit-layout oracle. Reversing the
`mov.b16` source positions changes 65,280 rows in that column alone.
The three refusal cases cover FP32 literals in byte lanes, mixed
literal types, and a wrong-width register.

[NVIDIA PTX MOV](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-mov) ·
[Capture source](../tests/ptx_mov_immediate/pack.cu) ·
[Per-form digests](../tests/ptx_mov_immediate/gb10.json)
