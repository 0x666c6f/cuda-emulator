# Whole CUDA files with inline PTX

The optional `inline_ptx_router` test includes the complete
[pinned router source](https://github.com/0x666c6f/sparkplug/blob/36832d679773cdb85e6f9bcddbc2922b0dd5898e/crates/sparkplug-cuda/kernels/k05_router.cu).
Its host function, template bodies, assembly and headers all go through preprocessing,
strict PTX lowering and compilation. At link time section garbage collection
drops unused functions that depend on the larger application. The test drives
the four original global kernels via `cudaLaunchKernelEx`, including all three
`k_router_gate` instantiations. It does not execute the application's host API.

## What ran

Two fixed seeds and ten shapes cover 1 to 65 token rows, 64 to 512 experts,
dimensions 512 through 3072 and top-k values 6 through 32. The cases include
equal logits, partial warps, normalized weights, both request modes for route
selection, fused grouping and the separate scan across 32-token chunks.
The fixture binds each externally declared shared-memory region before its grid.

| Operation | Evidence |
| --- | --- |
| `k_router_gate` | One, three and eight row templates. The test checks the logits against an independent tiled path in the same execution. |
| `k_router_gate_rows` | One grid loads complete input rows in shared memory. Every logit and the packed grouping scratch are in the comparison. |
| `k_router_select` | Selected experts, normalized weights and group records, including the small fused path and signed zero weight checks. |
| `k_router_fill` | Records in expert, token, slot order. The harness independently rebuilds each nonzero group from IDs and weights, including rows beyond the first warp. |

The default cache mode 2 uses an eviction policy and early vector loads.
Mode 1 issues the alternate hint and mode 0 uses the plain load path.
All three hardware builds had identical outputs on the same inputs.
The [manifest](../tests/ptx_units/gb10.json) pins the harness, public sources,
assembly inventory and the two input and output digests. CUDA 13.5 targeting
`sm_121a` on GB10 produced 325,328 32-bit words per seed and mode. The comparison
includes unused slots, sentinels and scratch, giving 650,656 words across two
seeds or 1,951,968 comparisons including the three cache modes. The modes
reuse the same data. The test also interchanges the first two destinations of
the real early vector load in a separate preprocessed copy. Both seeds
must report unequal logits. The direct volatile scalar warm-up load has an
unused result. Its value alone would be a poor negative control.

## Running the checks

Set `crate` to the `crates/sparkplug-cuda` directory of the pinned checkout.
The tests do not fetch dependencies or copy application source into this repository.
Use the normal release build. This test needs neither CUDA nor a GPU to replay.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCUDA_EMULATOR_PTX_FIXTURE="$crate"
cmake --build build --target cuda_emulator_sim
ctest --test-dir build -R '^inline_ptx_router$' --output-on-failure
python3 -IB tests/ptx_units/check.py g++ build/libcuda_emulator_sim.a 1 "$crate" --inventory
```

`--inventory` attempts every translation unit, including its host functions,
without substituting declarations or rewriting launch expressions. It logs
object compiler failures and checks the PTX inventory. `--require-all`
additionally requires all 26 objects. The two results are deliberately
separate. On `d699064` all 26 files passed strict lowering, covering 761
occurrences of 40 distinct spellings after repeated header expansion.
Only nine emitted complete objects in this configuration. The other 17 had
host-side errors, with overlapping causes in 13 files using function
attributes, three using occupancy queries, five using triple-chevron syntax
and one using the last-error API. These counts describe the pinned build,
not a claim that every translated function ran or that host APIs are covered.
Only the router is required to build and run in this new CTest.

To refresh the captures, assemble the same harness once for each hint.
For the default build omit the define. Run each executable without arguments
and then with `--holdout` in separate empty directories on GB10. Hash
`router.in` and `router.out` before proceeding to another run. Use the
site's GPU queue for all device executions.

```sh
nvcc -std=c++17 -O3 -lineinfo -gencode arch=compute_121a,code=sm_121a \
  -Xcompiler=-ffunction-sections,-fdata-sections -Xlinker=--gc-sections \
  -I"$crate/kernels" -I"$crate/include" tests/ptx_units/router.cu -o router
```

Use `-DSPK_L2HINT_K05=1` or `-DSPK_L2HINT_K05=0` for the other two builds.
The check makes no claims about cache residency, launch overlap or speed.

## Direct copy destinations

An inline PTX `cvta` can produce a 32-bit shared offset in the GB10 device
window. In a direct C++ `(uint32_t)__cvta_generic_to_shared(ptr)` input the
emulator instead has the low word of a host address. Both interpretations
can be in range at different offsets. Picking the first would sometimes
write to the wrong shared location.

For `cp.async` destinations the translator retains the complete address
of this direct conversion and checks its high and low words and the entire
destination range. It evaluates a nested call only once. The recognizer
accepts the C-style casts to `uint32_t`, `unsigned` and `unsigned int`.
It requires the cast of the call to be the entire input expression. Raw
registers, post-cast arithmetic and unrecognized spellings still use the
original checked decoder, which refuses a conflicting interpretation.

The required `inline_ptx_direct_copy` test needs no external source.
It checks 384 conflicting numeric offsets, including wraparound,
a corrupted high word and four expression controls. A separate hardware
digest covers 8,192 lanes, four side effects per lane, zero padding of
0 to 15 source bytes, cross-warp reads and unchanged sentinels. Both the
524,288 input bytes and 524,288 output bytes are in the digest. The test
also reconstructs every output from the inputs.

```sh
nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a \
  tests/ptx_units/direct.cu -o direct
ctest --test-dir build -R '^inline_ptx_direct_copy$' --output-on-failure
```

Run `direct` on a queued GB10 device, redirect standard output to a
binary file and compare its SHA-256 to `direct.gb10` in the manifest.
The CPU-only offset controls do not try to force a virtual address
placement on the machine running the test.
