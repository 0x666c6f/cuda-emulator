# PTX state spaces on a GB10

The [inline pass](INLINE_PTX.md) supports 30 address instructions over
live objects with a known layout. It uses the emulator's block storage
and cluster mappings. The host harness supplies object boundaries when
a host pointer alone has lost the device address-space information.
The CUDA C++ intrinsics and scheduler are unchanged.

## Instruction coverage

In the table, `S` is any one of `global`, `shared`, `shared::cta`,
`shared::cluster`, `local`, `const`, `param` or `param::entry`. A generic
address uses a 64-bit register. A specific address identifies a byte.

| PTX form | Lowering | Measured evidence |
| --- | --- | --- |
| `isspacep.S` | Test the binding or the mapped block and its rank | Eight predicates for each of 98,304 live addresses and five predicates on 60,928 mapped addresses |
| `cvta.to.S.u64` and `cvta.S.u64` | Convert a bound object or a byte in the shared region in either direction | Pointers and aliases, byte offsets and actual loads. Includes two seeds for 42 mixed layouts |
| `mapa.u64` and `getctarank.u64` | Map the generic pointer to the same offset in another block, or read its absolute rank | All peer ranks in clusters of 1, 2, 3, 4, 5 and 8 blocks |
| `mapa.shared::cluster.{u32,u64}` and `getctarank.shared::cluster.{u32,u64}` | Decode and encode the rank slot with bounds checks | Both widths agree with the generic address and the native mapping |

Read the [PTX ISA state-space tests](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-isspacep),
[address conversion](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvta),
[mapa](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-mapa)
and [getctarank](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-getctarank).
Numerical bases below are observations on GB10 with CUDA 13.5.

## Observations

The bits are ordered `global`, `shared`, `local`, `const`, `param`,
`shared::cta`, `shared::cluster`, `param::entry`, starting at bit zero.
Only in-bounds addresses were tested on the device.

| Live object | True predicates | Flags |
| --- | --- | ---: |
| Global allocation | global | 1 |
| Own shared | shared, shared::cta, shared::cluster | 98 |
| Local stack | local | 4 |
| Constant symbol | const | 8 |
| Grid constant argument | global, param, param::entry | 145 |

The cluster test checks the first two shared predicates, the cluster
predicate, global and local. For a peer only the cluster predicate is
true among these five. All 11,776 self and 49,152 peer records matched
native calls including the pointer returned by
`__cluster_map_shared_rank`. Using the local block predicate instead of
the cluster predicate corrupts exactly the 49,152 peer records. An
independent rank-relative equation also fails on every peer.

For the contiguous layout used here, the specific shared address is
`rank * 0x1000000 + 0x400 + byte_offset`. The rank is absolute within
the cluster. A layout probe found that dynamic memory following a single
static array and declared with alignment 128 starts at the next multiple
of 128. In the 14 new static sizes, three block sizes and two seeds in
[layouts.cu](../tests/ptx_address/layouts.cu), ignoring that padding
breaks the dynamic address on **all 86,016 records**. Loads also exercise
the last local word, a constant symbol and a grid argument. The global
round trip on that argument preserves the actual pointer.

The [pipeline test](../tests/ptx_address/pipeline.cu) checks more than
reversibility. A converted address is narrowed to a 32-bit word and
consumed by `cp.async`. The second program then exchanges the loaded
128 bits with a different value. Each of the 32,768 rows checks the
address, the copied data, the old word and the final data. It requires
the atomic switch for the second program. Both paths use the same
shared decoder. An ambiguous low word from the legacy C++ shared
conversion and a different valid device offset causes a stop.

## Harness contract

Define `CUDA_EMU_ENABLE_CLUSTER` before `cuda_builtins.h` and include
`ptx_traps.h` with translation enabled. Cluster operations require all
participating blocks to be resident in the emulator. Place the launch's
static prefix and any alignment padding in the shared region before the
dynamic suffix. Only this contiguous layout is supported. A host library
static or an unregistered host stack address has no inferred device offset.

For a non-shared object construct a host-side
`emu::ptx::Region(space, pointer, length_in_bytes, specific_base)` in a
running lane. Keep it alive for all accesses to that object. The optional
base defaults to zero. A global binding uses the actual generic address.
For parameters use the CUDA argument layout. The single local array in
these probes ends at `0xfffdc0`. The single constant symbol starts at
zero. These are explicit fixture assumptions. There is no model here for
arbitrary compiler stack frames, relocation, callees or multiple constant
symbols. Bindings are local to the executing lane even across a barrier.
A grid parameter is readable as global but stays read-only.

Unknown pointers in space queries, unbound state addresses, collisions,
overflow, invalid ranks and omitted cluster support fail closed. Existing
ordinary global memory operations still require a real, aligned, live host
object. A known binding additionally checks the space, bounds and write
permission. There is no arbitrary host-pointer validation. This is a
layout-dependent PTX subset, with no change to the C++ name count.

## Replay

The [test directory](../tests/ptx_address/) contains the replay and its
[SHA-256 digests](../tests/ptx_address/gb10.json). The default test checks
input and output bytes, all 30 distinct PTX forms, 32 invalid cases and
the changed predicate. The 64-byte classification records and 80-byte
mapping records contain address differences, predicates, round-trip
equalities and dereferenced values. The separate `probe.trace` file holds
process-specific virtual pointers. The test validates global identity and
all aliases first. Then, only for global, it removes the process address
base. It checks every remaining base and specific address as two unsigned
32-bit words. No virtual address is used as a portable golden value.

Run `ctest --test-dir build -R '^inline_ptx_address$' --output-on-failure`
after building the emulator. For fresh captures use CUDA 13.5 with a
GB10 and the repository root as the working directory. Use a new directory
for the output.

```sh
set -eu
d=$(mktemp -d)
t=tests/ptx_address
build() {
  nvcc -std=c++17 -O3 -lineinfo -gencode arch=compute_121a,code=sm_121a "$@"
}
for k in classify mapping; do
  build "$t/$k.cu" -o "$d/ptx-$k"
  build -DNATIVE "$t/$k.cu" -o "$d/native-$k"
done
build "$t/pipeline.cu" -o "$d/ptx-copy"
build -DUPDATE128 "$t/pipeline.cu" -o "$d/ptx-chain"
build "$t/layouts.cu" -o "$d/mixed"
```

Run the following on the device in a single correctness job.

```sh
set -eu
cd "$d"
for k in ptx-classify native-classify ptx-mapping native-mapping ptx-copy ptx-chain; do
  for n in 1 2; do
    mkdir "$k-$n"
    (cd "$k-$n" && "../$k" && sha256sum *.in *.out)
  done
done
mkdir mixed-first mixed-second
(cd mixed-first && ../mixed && sha256sum layout.in layout.out)
(cd mixed-second && ../mixed --holdout && sha256sum layout.in layout.out)
```
