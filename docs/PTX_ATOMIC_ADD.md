# Floating-point atomic additions on GB10

The [inline translator](INLINE_PTX.md) supports 292 spellings of floating
`atom.add` and `red.add` in the [test catalogue](../tests/ptx_atomic_add/generate.py).
Each can execute in the emulator. Each was also assembled and executed
as written by CUDA 13.5 for `sm_121a`. This change covers instructions.
It supplies no declarations for CUDA C++ overloads.

## Operation

| PTX form | Implementation | Evidence |
|---|---|---|
| `atom.add.noftz.{f16,bf16}` | Relaxed update of one 16-bit component, nearest even, preserve subnormals | Both signs and all ordered pairs in each format, including both NaN classes, global and shared, with the neighboring half checked |
| `atom.add.noftz.{f16x2,bf16x2}` | Two 16-bit updates, original component bits returned in one packed register | Same exhaustive check, with an independent permutation of the high components |
| `atom.global.add.v{2,4}.f32`, including the `.global.cta` and `.global.sys` orders emitted for C++ | Update separately, flush subnormal inputs and outputs preserving sign. Return the original bits even when the arithmetic flushes | Two seeds, native `atomicAdd`, `atomicAdd_block` and `atomicAdd_system` versus direct PTX on both vector types |
| `atom.add.f32`, `atom.add.noftz.f32` | Default global flush, preserve for shared and for explicit `.noftz` | Full word tests include ±0, signed subnormal inputs, cancellation, infinities, finite overflow, both NaN classes and half-ulp ties |
| Vector forms on global memory | Naturally aligned groups up to 16 bytes, 2/4/8 registers for 16-bit scalars or 2/4 for packed and FP32 instructions | 4,096 records per spelling, control words beyond each written range |
| Corresponding `red` forms | Same numerical updates with no register result | Check written components and all untouched words independently |

An explicit shared operand uses a 32-bit offset. Generic and global inputs use
64-bit addresses. The catalogue covers the implicit relaxed order and selected
explicit `.relaxed` operations using `.cta`, `.gpu` or `.sys`. It includes
the explicit spaces of the table and default forms. Generic vector inputs must
also refer to global memory. The host checks the entire range before the first
write, including known read-only bindings, weights and shared bounds. Memory
outside registered objects must still denote valid live objects of sufficient
size. Local stack memory is refused. When the cluster header is enabled,
other known shared windows are refused as well.

Use `CUDA_EMU_ATOMICS` and link with `-latomic` where required. Race-instrumented
execution, stronger orders, invalid shapes, unsupported type or scope combinations
and omitted `.noftz` for short types are outside this path. Scope uses the core
atomics implementation. The tests do not establish device-to-host visibility
or multiple-device ordering. See the [PTX atom](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-atom)
and [red](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-red)
instructions, and [CUDA atomicAdd](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#atomicadd).

## What the tests compare

* [Ordered updates](../tests/ptx_atomic_add/ordered.cu) use ten native overloads
  in a second device build. The four short-type calls run against both global
  and shared memory. For each of two seeds 131,072 rows × 14 cases yield
  1,835,008 records with old values, post-update data and untouched words.
  Input and output bytes agree across CUDA, PTX and translation. The
  [integer reference](../tests/ptx_atomic_add/reference.h) also checks each
  component. It aligns the smaller significand exactly where it can change
  rounding, adds or subtracts unsigned integers and compares the remainder
  to a half step. It includes no emulator header. NaN arithmetic returns
  the positive all-ones magnitude. A returned NaN keeps its original bits.
* [Spelling matrix](../tests/ptx_atomic_add/forms.cu) compares 1,196,032
  records from all 292 forms. The check requires set equality with the
  translator and a hardware digest for the generated source and data.
* [All short input pairs](../tests/ptx_atomic_add/sweep.cu) assign one row
  to each 16-bit value `a`. For `i = 4096 * plane + j` the second word is
  `(40503*i + 173*a + 7) mod 65536`. The odd multiplier permutes all right
  operands for each left operand. XOR with fixed masks yields a bijection
  on the packed upper pair as well. A plane stores one record per row.
  Each comparison ORs the XOR of observed and expected bits into persistent
  fields for return values, contents and neighbors. A discrepancy cannot
  cancel. Counts and checksums also cover the input and result sequence.
  Both formats together test 8,589,934,592 distinct ordered pairs, four
  instructions per pair, six scalar updates per pair. All error masks on GB10
  are zero. The [digests](../tests/ptx_atomic_add/gb10.json) store all 32
  planes and a shorter pass. CTest checks every left operand with four right
  operands. Use `--every` for the full emulator replay.
* [Simultaneous writers](../tests/ptx_atomic_add/contention.cu) test 768 groups
  of 128 lanes. Each component has an exactly representable sequence whose
  predecessors must occur once each. The two device histories differ by
  1,037,385 bytes. For the two separate adjacent shared updates, the recipient
  lanes had different predecessor ranks 83,406 and 84,043 times. All 10,752
  per-component predecessor sets agree. The check also detects a deliberate
  duplicate. These are ordering invariants. No raw schedule equality or
  indivisible vector snapshot is claimed.

The [runner](../tests/ptx_atomic_add/check.py) changes three real PTX inputs
before translation. Reversing two components changes 111,746 records.
Disabling global flush in one four-wide call changes 19,205 records
(67,466 components). Changing packed FP16 to BF16 changes 98,673 records
in each space. All old and unrelated values must remain intact. There are
22 named rejection checks and adjacent valid stores.

## Reproduction

Configure and build the simulator. The CPU runner takes the C++ compiler,
the static library and its optimization level. Use an absolute library path.

```sh
ctest --test-dir build -R '^inline_ptx_atomic_add$' --output-on-failure
python3 -IB tests/ptx_atomic_add/check.py g++ "$PWD/build/libcuda_emulator_sim.a" 3 --every
```

To reproduce the captures, start in the repository root with CUDA 13.5.
Keep outputs from different builds and seeds separate.

```sh
set -eu
src="$PWD/tests/ptx_atomic_add"
d="$(mktemp -d)"
python3 -IB "$src/generate.py" "$d"
cd "$d"
for unit in ordered sweep forms contention
do
  nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -lineinfo -I . "$src/$unit.cu" -o "$unit"
done
nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -lineinfo -DNATIVE "$src/ordered.cu" -o native
```

Run the following as a correctness job on GB10 from the build directory.

```sh
set -eu
for unit in ordered native
do
  mkdir "$unit-1" "$unit-2"
  (cd "$unit-1" && "../$unit" && sha256sum ordered.in ordered.out)
  (cd "$unit-2" && "../$unit" --holdout && sha256sum ordered.in ordered.out)
done
for seed in first second
do
  mkdir "matrix-$seed" "history-$seed"
  (cd "matrix-$seed" && ../forms && sha256sum forms.in forms.out)
  (cd "history-$seed" && ../contention && sha256sum histories.out)
done
for kind in f16 bf16
do
  for plane in sample $(seq 0 15)
  do
    ./sweep "$kind" "$plane"
    sha256sum "$kind-$plane.out"
  done
done
```
