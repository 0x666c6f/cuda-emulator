# Constant-memory loads with signed byte displacement

The existing constant address binding mechanism now supports signed byte
displacements on all 39 scalar, vector and b128 `ld.const` spellings.
This standalone addition handles register-plus-literal forms. The separate
#780 change handles bare registers. The emulator adds the offset at the
register width, checks alignment of the effective constant address, and
requires every accessed byte to be in the same bound constant region.

CUDA 13.5.79 gate 1273 executed each spelling with both 32- and 64-bit state
registers and with positive decimal and negative hexadecimal displacements.
There are 156 distinct slots, eight lanes per slot, and 32 raw bytes per
record. Both runs produced the same 39,936-byte corpus. The load test uses
divergent immutable addresses and includes both scalar extension and
vector footprints. The [form map](per_form_map.json) specifies raw slot
order and capture digests. See [PTX addresses as operands](https://docs.nvidia.com/cuda/parallel-thread-execution/#addresses-as-operands)
for signed offset syntax.

CPU checks compare the complete output to an independent byte oracle and
the GB10 corpus across three block-order policies. Three malformed operands
are rejected by ptxas and the translator, and the translator refuses one
literal outside the signed 32-bit contract. Runtime controls check
misalignment, crossing the bound end, and attempting to use global
storage as a constant symbol. Two shifted-address controls change
only the predicted slots.

To recapture through a nonexclusive gate on Spark A, generate the fixture
with `python3 -B forms.py <temporary-directory>/forms.inc`, then build
`run.cu` with `/usr/local/cuda-13.5/bin/nvcc -arch=sm_121a -std=c++17 -O2`
and add the generated include directory with `-I`. Run the executable twice
with different output paths and compare both outputs to `gb10_golden.bin`.
Replay with `ctest --test-dir <build> -R '^inline_ptx_const_displacement$' --output-on-failure`.
