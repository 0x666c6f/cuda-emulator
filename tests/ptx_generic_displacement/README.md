# Generic-memory loads and stores with signed displacement

This standalone addition handles register-plus-literal operands on the 188
documented generic load/store spellings. The separate #734 patch covers
register-only operands. The effective 64-bit address is calculated before
checking its natural alignment and provenance. The replay uses explicitly
bound global allocations, this CTA's dynamic shared storage and the current
lane's local stack. The 256-bit variants require global memory.

Spark A nonexclusive gate 1283 used CUDA 13.5.79 for `sm_121a`. Both runs
matched all 288,768 bytes across 376 operand forms with eight raw 96-byte
records per form. Smaller shapes visit all three spaces. Wide forms use
global memory. Load records hold raw registers. Store records preserve
the entire tile and both guard regions. The [form map](per_form_map.json)
defines slot order. See [PTX addresses as operands](https://docs.nvidia.com/cuda/parallel-thread-execution/#addresses-as-operands)
for signed displacement syntax.

CPU replay checks an independent byte oracle and three block-order policies.
Eight malformed or unsupported addresses are rejected by ptxas and the
translator. Two extra literals are refused by the translator as outside the
signed range. Runtime traps cover misalignment, crossing a bound allocation,
storing into a constant binding and attempting a 256-bit access to local
memory. Two wrong-address controls must affect only the predicted records.
The replay measures addressing and values within each tested space. Cache
residency and cross-lane memory ordering are outside its scope.

To recapture through a nonexclusive gate on Spark A, generate the fixture
with `python3 -B forms.py <temporary-directory>/forms.inc`, then build
`run.cu` with `/usr/local/cuda-13.5/bin/nvcc -arch=sm_121a -std=c++17 -O2`
and add the generated include directory with `-I`. Run the executable twice
with different output paths and compare both outputs to `gb10_golden.bin`.
Replay with `ctest --test-dir <build> -R '^inline_ptx_generic_displacement$' --output-on-failure`.
