# Sparkplug CUDA Functional Emulator

Runs supported CUDA kernels on a CPU and checks what they compute. No GPU, CUDA
toolkit or model is needed. It says nothing about speed: it models neither
timing, caches nor occupancy.

Blocks and warps run as fibers, with selected shuffles, barriers, shared
memory, async copies, FP16 and MXFP4 operations. [Supported CUDA](docs/CUDA_SCOPE.md)
has the list and its limits. A kernel that needs more does not compile, or stops with
a message.

## Quickstart

Use Linux with GNU C++, CMake 3.16 or newer and Make.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
build/quickstart
```

[examples/quickstart](examples/quickstart) runs
[a small kernel](examples/quickstart/block_sum.cu) from its `.cu` file and
compares every result.

CPU CI adds `-DSPARKPLUG_EMULATOR_FIXTURES=ON` to the first CMake command.
This enables four more checks on little-endian Linux with glibc, g++ and Python 3.8+
without a Sparkplug checkout. Run just these checks after building with
`ctest --test-dir build -L standalone_fixture --output-on-failure`.

For three additional checks, select [Fast standalone CPU fixtures](.github/workflows/standalone-fixtures.yml)
in Actions and choose **Run workflow**. One Arm Linux job runs `shadow_draft`,
`columns_exponent` and `mma_exact` in sequence, with two minutes per step and
six minutes total. These synthetic checks need only this checkout and give no
device parity or certification credit. Pushes and pull requests do not start them.

## Optional CI with Sparkplug sources

To run the four pinned CPU checks in Actions, select
[Pinned Sparkplug CPU fixtures](.github/workflows/sparkplug-fixtures.yml)
and choose **Run workflow**. This manual job checks out public Sparkplug
at the commit below. One Arm Linux runner runs `k05_router` (3 minutes),
`k12_smqa` (7), `k11_extend` (2) and `l1_mma_route` (4) sequentially.
These are step limits, with 18 minutes total including checkout. Each step
requires exit 0 and its expected results. K12 includes its built-in fault
checks. K11 runs extend only, without `--mutate` or `--sanitize`, and L1
runs without `--falsify`. Push and pull request jobs stay independent.

For the [seeded K14 sampler](tests/k14_seeded/README.md), select
[Seeded K14 CPU sampler](.github/workflows/k14-seeded.yml) and choose **Run workflow**.
This separate Arm Linux job checks out the same public Sparkplug commit and
installs Rust 1.85.1 with rustup. It runs the synthetic fixture once on up to
two CPUs, including its built-in ordering and fault checks. The fixture has
five minutes and the whole job has ten. Automatic CI and CTest stay independent
of both the Sparkplug checkout and Rust.

### Local runs

On little-endian Linux with GNU C++17, glibc, Python 3.9+, Git and sha256sum,
supply a local [public Sparkplug](https://github.com/0x666c6f/sparkplug) checkout
at `daa208b9142bcdd594e85aae89a371ba24d63e94`. Select one or more checks by name.
For example, from the emulator root:

```sh
python3 -B tools/run_sparkplug_fixtures.py --source /path/to/sparkplug k05_router k06_batch
```

The local runner accepts these selections. No fixture runs by default.

- Conversion and routing: `k04_e4m3` (Python with the tarfile data filter),
  `k05_router`, `k06_batch`, `k06_line`, `k06_reduce`, `k06_reduce_fma`, `k07_ring`.
- Column storage: `k08_storage` (always in ascending block order; any other
  `--block-order` is refused).
- Attention: `k09_gdp` (includes its fault builds), `k10_prefill`, `k11_extend`, `k12_smqa`.
- [`p11_decode`](tests/p11_decode/README.md) compares K10 prefill with single-row K09 decode
  and an independent CPU reference. It includes four faults and skips the fused K10 path.
- Arithmetic: `in_range` (two helpers that K10 uses; no kernel runs).
- Head and sampling: `k13_head_post` (three stub launchers), `k13_screen_rows`,
  `k13_l1_route`, `k14_weights`, `k14_verify`, `l1_route`, `l1_mma_route` (sets its own three block
  orders and refuses a nondefault `--block-order`).

The runner checks HEAD, tree and input bytes, stages tracked files privately
and lets Git-backed checks read pinned objects locally. `k08_storage` checks
and copies its own pinned files from the checkout. The runner never fetches.
It runs one fixture at a time on up to two CPUs with a shared ten-minute
budget. The log separates staged source bytes from each child's stdout
length and SHA-256. Neither measures disk traffic or device parity.

Exit 0 means every selected CPU check passed. The one expected open gate,
`k13_l1_route`, must report only `spk_linear_launch` missing, complete the
tagged L1 comparisons and refusal checks, and exit 4. The runner continues
with the remaining selections and returns 4 separately from passes. Missing
inputs or binaries, incomplete results, unexpected exits (including 0 for
the open gate) and timeouts fail the run even if a gate was expected.
These synthetic checks confer no certification credit.

To vary the order of whole blocks, pass `--block-order descending` or
`--block-order seeded:17` before the fixture names. The default is `ascending`
(x changes fastest). The runner sets the order for its children and ignores
the parent environment's order. For a standalone binary set
`SPARKPLUG_EMU_BLOCK_ORDER` to any of these three forms before launching.
Use a decimal unsigned 32-bit seed. Each grid restarts its traversal without
drawing from the warp and lane random stream. Different seeds can give the
same order. Invalid settings and seeded grids larger than 2^64 − 1 blocks
stop the launch.

A later block can hide a stray write by overwriting it with the expected
value. Compare results with an oracle in each order. Blocks still run one
at a time, so this cannot check overlap or device memory ordering.

These are synthetic CPU oracle checks. They grant no device parity or certification.
Neither the package nor automatic CI needs this checkout. Run the runner controls alone
with `python3 -B tests/test_sparkplug_fixtures.py` from the emulator root.

## Use it in a project

Install the package, then build the same example against it:

```sh
cmake --install build --prefix "$PWD/build/package"
cmake -S examples/quickstart -B build/example -DCMAKE_PREFIX_PATH="$PWD/build/package"
cmake --build build/example
build/example/quickstart
```

`find_package(sparkplug_cuda_emulator)` gives the target `sparkplug::cuda_emulator`.
`add_subdirectory` gives the same target; set `BUILD_TESTING=OFF` for the library
alone. With a different build system, use the floating-point, aliasing and fiber
flags of the CMake target. The `cuda_runtime.h` and `cuda_fp16.h` stubs belong on
the include path only for emulator translation units.

The project was first called `sparkplug-cuda-sim`. The CMake target
`sparkplug_cuda_sim` and the names in the sources keep working.

## API and ABI

[emu/api.h](emu/api.h) has both numbers. They are separate from the adapter's below.

- **API 1** is [this list](docs/CUDA_SCOPE.md), checked by [tests/api.cpp](tests/api.cpp). A new name keeps the
  number. A removed name, or another type or meaning, takes the next one.
- **ABI 2** is the memory that a caller shares with the built library. Call
  `emu::require_build()` before the first `run_grid`, in every source file that
  includes a kernel: each call checks only the file it is in.

`require_build()` stops the program if that file and the library differ in the API or
ABI number, or in the sizes and offsets listed in `emu/api.h`, or if the file fuses a
product and a sum. It sees nothing else. Headers that differ in another way pass, and
so does a file built without `-fno-strict-aliasing`, `-U_FORTIFY_SOURCE` or
`-fno-extern-tls-init`. The CMake target sets these three, and `-ffp-contract=off`
against fused sums.

[The CPU workflow](.github/workflows/cpu.yml) runs the commands above in Release and
Debug, on x86-64 and Arm. Nothing is released yet: see [the plan](docs/RELEASES.md).

The package certifies nothing about a consumer's kernels: its own tests cover only the
emulator. The repository also has a checker for a consumer's
[proof manifest](docs/PROOF_MANIFEST.md), which is not installed. It compares records and
signatures, and runs no kernel.

## Sparkplug adapter API 2

This revision supports the Sparkplug hosttest at commit
`6221cc9f16ab75aa72327659076576cb4212065e`, the one in
[adapters/sparkplug/source.commit](adapters/sparkplug/source.commit).
Sparkplug owns the K03, K11 and P1 hosttest entry points, their actual `.cu`
and `.cuh` sources, and the Rust fixtures and scalar reference. The adapter
interposes the CPU equivalents on those original translation units. The
standalone library has no Sparkplug build dependency.

For a Sparkplug consumer build:

1. Check the Sparkplug revision and the production file digests from its root.

   ```sh
   test "$(git rev-parse HEAD)" = "$(cat "$SPARKPLUG_CUDA_SIM_ROOT/adapters/sparkplug/source.commit")" &&
     sha256sum --strict -c "$SPARKPLUG_CUDA_SIM_ROOT/adapters/sparkplug/source.sha256"
   ```
2. Compile `adapters/sparkplug/runtime.cpp` and link it with the core library
   and Sparkplug's original `k03_emu.cpp`, `k11_emu.cpp` and `p1_emu.cpp`.
   Use an angle-bracket include for their `cuda_emu.h` so they select the
   adapter rather than the sibling header in the original hosttest.
3. Put the standalone `adapters/sparkplug`, `emu` and `emu/include` on
   the consumer's include path in that order. Then add Sparkplug's
   `crates/sparkplug-cuda/{kernels,shim,include}`. Compile the original
   wrappers in their original locations so their relative source paths resolve.
4. Pin the simulator Git commit alongside the Sparkplug commit in the consumer
   build. Run Sparkplug's existing hosttest suite against the pair before
   updating either pin.

Supported behavior is the hosttest's functional subset. It models neither timing,
L2, occupancy nor device memory ordering. A block stops when only some of its threads
reach a barrier, or when they wait at different ones.
The P1 host wrapper continues to use its existing host reduction shim.

By default the adapter drops `SPK_CUDA` calls, and `emu::runtime` has neither a
stream nor a `probe_out`. A launcher that needs them can opt in: define
`SPARKPLUG_EMU_SYNC_STREAM` before including the adapter and call
`emu::sync_runtime`. [Its tests](tests/s2_stream/README.md) list what it accepts
and refuses. It is outside API 2.

For the K11 host wrapper only, compile `k11_emu.cpp` with `-DSPARKPLUG_EMU_K11_FMAXF`
to keep the numeric argument when its neighbor is a signaling NaN. This
[optional binding](tests/k11_fmax/README.md) is outside API 2. It leaves
`common.cuh` and the default build unchanged.

## CPU concurrency diagnostics

The emulator can expose scheduling-sensitive functional bugs without a GPU. Strict block and masked-warp rendezvous reject missing participants and inconsistent sites/masks for supported operations. The existing opt-in race-check target also checks byte conflicts in explicitly registered global buffers and dynamic shared memory; atomics do not imply an unrelated memory fence. Adversarial scheduling can compare complete output bytes across fixed and seeded block/warp permutations.

See the [concurrency checks](docs/CUDA_SCOPE.md#adversarial-scheduling-and-byte-comparison) and the [race-check scope](docs/CUDA_SCOPE.md#opt-in-race-check-for-shared-memory). These diagnostics are useful on CPU-only CI but do not establish device timing, physical scheduling, or absence of all hardware data races.

## Provenance and license

The original public Sparkplug tree is
`0ac102cb7f5c1020bb84c27183b96fd8edd4c56f` at commit
`cdef412abcfe8b59891762f33b036444aa01dcde`.
It was read from the Spark A source bundle with SHA-256
`c827119428dc3f133d4f69bcd2168acef1d47f03af0509d2e201a11e996355cb`.
[SOURCE_MAP.tsv](SOURCE_MAP.tsv) records the source path, Git blob and SHA-256
for each extracted source and each consumer wrapper. The first local commit
imports the license, notice and six emulator files byte for byte. The next
commit makes the boundary explicit and adds the standalone build and tests.

[LICENSE](LICENSE) is Apache-2.0. [NOTICE](NOTICE) is Sparkplug's, unchanged, so it
also names files that are not here. The one that applies to a file here is CUTLASS,
for the MXFP4 operand layout. It has that file's old path,
`crates/sparkplug-cuda/prototypes/hosttest/emu/mxf4_emu.h`; here the layout is in
`emu/mxf4_emu.h` and `adapters/sparkplug/mxf4_emu.h`. The [BSD-3-Clause terms](LICENSES/BSD-3-Clause-CUTLASS.txt) accompany
that attribution. `python3 tools/check_core.py` compares the unchanged files with
their recorded hashes and checks that the core includes nothing from outside itself
but the C and C++ libraries.
