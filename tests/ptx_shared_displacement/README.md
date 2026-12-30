# PTX shared-memory byte displacements on GB10

The inline translator now accepts register-plus-literal addresses on the existing plain and volatile CTA shared-memory loads and stores. CUDA 13.5.79 accepts both 32- and 64-bit state-space registers with the signed byte offset written as `[base+16]` or `[base+-0x10]`. The effective address is computed at the register width before checking alignment and resolving CTA shared memory. The new path traps if either end of the effective access lies outside the CTA's shared memory. The literal subset permits signed 32-bit decimal and hexadecimal values. PTX constant expressions and cluster or generic addresses are outside this fixture.

Each of the 312 existing opcode spellings runs with both address widths and both offsets, for 1,248 separately observed operand forms. The capture uses two CTAs with 32 threads each. Four lanes in each CTA emit records. Each lane writes one 48-byte record per form. A load records its raw destination registers, including sign extension and floating-point bit patterns. A store records the entire 48-byte shared-memory window, including both guards and the untouched tail of the target. Neighboring records use different data. Volatile cases verify address and value behavior in a CTA. No additional memory-ordering or cross-device scope is inferred.

Spark A nonexclusive gpuq gate 1210 built the generated CUDA fixture for `sm_121a` with CUDA 13.5.79 and ran it twice. Both 479,232-byte captures matched each other and the initial four-thread launch from gate 1208. Their SHA-256 is `0032ae12bb473aa87ad938265ee0ed88a7c27cfb952f3c6d7ee2ad3729422af2`. [The form map](per_form_map.json) gives the zero-based slot and exact PTX operand for every captured case. A separate byte-level oracle derives the expected register values and all store bytes from the fixture inputs.

The CPU replay compares all the bytes in ascending, descending and seeded block order and checks host-style shared address bindings separately. Sixteen malformed addresses were rejected by ptxas and the translator. Runtime controls check misalignment, the aligned one-past address and an effective address below the shared window. Three planted wrong addresses must change only the selected per-lane records, including a store into a guard.

## Reproduce

From this fixture directory, submit the following payload to a nonexclusive `gpuq` gate on Spark A. The generated include and both raw captures use a temporary directory.

```sh
set -eu
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
python3 -B forms.py "$d/generated.inc"
/usr/local/cuda-13.5/bin/nvcc -arch=sm_121a -std=c++17 -O2 -I"$d" run.cu -o "$d/probe"
"$d/probe" "$d/first.bin"
"$d/probe" "$d/second.bin"
cmp "$d/first.bin" "$d/second.bin"
cmp "$d/first.bin" gb10_golden.bin
sha256sum "$d/first.bin" "$d/second.bin"
python3 -B check.py --ptxas /usr/local/cuda-13.5/bin/ptxas
```

From the project directory, replay with `ctest --test-dir <build> -R '^inline_ptx_shared_displacement$' --output-on-failure`. See [NVIDIA's PTX address operands](https://docs.nvidia.com/cuda/parallel-thread-execution/#addresses-as-operands) for the assembly syntax.
