# sparkplug-cuda-sim

A CPU library for the CUDA operations already emulated by Sparkplug's hosttest.
It runs blocks and warps as fibers, including selected shuffles, barriers, shared
loads, async copies, FP16 and MXFP4 operations. Its checks use synthetic inputs.

## Build and test

Use Linux with GNU C++, CMake 3.16 or newer and a native build tool such as Make.
The standalone target uses C++17 and the system C and C++ libraries.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 1
ctest --test-dir build --output-on-failure
```

The CMake target is `sparkplug_cuda_sim`. A CMake consumer can use
`add_subdirectory` and link to it. Set `BUILD_TESTING=OFF` for the library alone.
With a different build system, use the same floating-point, aliasing and fiber
flags as the CMake target. The `cuda_runtime.h` and `cuda_fp16.h` stubs belong
on the include path only for emulator translation units.

## Sparkplug adapter API 1

This revision supports the Sparkplug hosttest at the commit in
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
L2, occupancy nor device memory ordering. The original barrier scheduler can
detect partial participation, but it does not distinguish static barrier sites.
The P1 host wrapper continues to use its existing host reduction shim.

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

[LICENSE](LICENSE) is Apache-2.0. [NOTICE](NOTICE) preserves the upstream
attributions, including the attribution for the MXFP4 operand layout from
CUTLASS. The [BSD-3-Clause terms](LICENSES/BSD-3-Clause-CUTLASS.txt) accompany
that attribution.
