# Coherent global L1 no-allocate loads and stores with signed offsets

CUDA 13.5.79 accepts a signed 32-bit literal byte displacement from a 64-bit
global address register on `sm_121a`. Before this change the inline translator
required the register alone for this instruction family. Effective-address
alignment, bound-region extent and read-only protections are checked by the
existing global access helpers after applying the displacement.

The fixture covers 27 existing loads and 12 existing stores. The opcode
set includes all 34 coherent `.L1::no_allocate` spellings in CUDA 13.5's
generated `cuda/__ptx/instructions/generated/{ld,st}.h` and five existing wide
translator variants. The coherent plain and volatile, generic, local,
constant, shared, and noncoherent global families have separate coverage.

Each opcode runs with `+1`, `+-0x21`, `+2147483647`, and `+-2147483648`.
The base is deliberately unaligned. The large offsets also place it outside
the test object's range while the effective address lands inside. Each of
the 156 operand forms records eight independent 96-byte results. Load records
preserve the complete destination registers. Store records preserve the
entire modified tile, including both guards and untouched target bytes.

Spark A nonexclusive gate 1256 compiled the same fixture for `sm_121a` with
CUDA 13.5.79. Two executions returned identical 119,808-byte outputs, SHA-256
`3c30ea4b5f34ed01e52fbc0650ff7c150e9a83df15c86f07b63be884c95832c9`.
[The form map](per_form_map.json) gives the raw slot order. CPU replay uses
ascending, descending and seeded block traversal, and a byte-level oracle
checks every output. Two independent wrong-address controls must affect only
the predicted load records or store guard bytes.

The translator and ptxas reject eight malformed or unsupported operands.
The translator also refuses an out-of-contract signed displacement in both
directions. Runtime traps cover misalignment, a partial store beyond a bound
global region and a store into registered read-only weights. These are
emulator diagnostics for invalid accesses. The hardware evidence covers
address selection and byte values. Cache residency, cache timing and
universal bounds for unregistered host pointers are outside this fixture.

See [PTX addresses as operands](https://docs.nvidia.com/cuda/parallel-thread-execution/#addresses-as-operands)
for the signed literal and address syntax.

## Reproduce

From this fixture directory, submit the following payload to a nonexclusive
`gpuq` gate on Spark A.

```sh
set -eu
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
python3 -B forms.py "$d/forms.inc"
/usr/local/cuda-13.5/bin/nvcc -arch=sm_121a -std=c++17 -O2 -I"$d" run.cu -o "$d/probe"
"$d/probe" "$d/first.bin"
"$d/probe" "$d/second.bin"
cmp "$d/first.bin" "$d/second.bin"
cmp "$d/first.bin" gb10_golden.bin
python3 -IB check.py --ptxas /usr/local/cuda-13.5/bin/ptxas
```

CPU replay runs with `ctest --test-dir <build> -R '^inline_ptx_global_no_allocate_displacement$' --output-on-failure`.
