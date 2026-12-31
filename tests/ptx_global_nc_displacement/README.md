# Noncoherent global loads with signed byte displacement

This fixture covers register-plus-signed-literal addresses on all 130
`ld.global.nc` opcode spellings handled by `CACHE` and `LOADS` in the
translator, including the 27 typed ones (`u8` to `f64`, scalar, `v2` and `v4`)
that libcu++ and CUB use. A narrow `.s` type sign-extends into its 32-bit
register and the other types zero-extend; the GB10 capture shows the same. The effective address uses the 64-bit register plus a signed
32-bit byte offset. The lowerer sends the effective address through existing
alignment and full-range read-only weights checks. The bounds observed by
the emulator are those declared for the launch; invalid GPU accesses are
outside the hardware comparison. Cache residency, eviction effects and
cross-agent coherence are outside this fixture.

Each opcode runs with four displacements: `+33`, `+-0x21`,
`+2147483647`, and `+-2147483648`. The unaligned base and aligned
effective address distinguish which address is checked. The large offsets
place the base outside the allocation while the actual access is within it.
Each of the 520 operand forms writes eight independent 32-byte records,
retaining complete destination registers and zero-filled unused bytes.

CUDA 13.5.79 on Spark A compiled the final fixture for `sm_121a` in
nonexclusive gate 2261 (driver 580.196.07). Both runs matched
(133,120 bytes, SHA-256 `9c06cdccc16a09aeacc4f99525d83e3a915b413f33c1b9ab021bbc1574f6c59a`).
The 412 forms of the first capture (gate 1226) gave the same bytes again.
[The form map](per_form_map.json) lists the zero-based slot order and captured
source hashes. CPU replay uses ascending, descending and seeded block
traversal. An independent byte oracle checks every slot. Two wrong-address
controls must return specific neighboring values in the affected slots only.
Three runtime controls check misalignment, a vector access that extends
outside the bound weights region, and an access that misses it entirely.

Three malformed offsets and 32-bit global registers are rejected by both
CUDA 13.5 ptxas and the translator. One large literal is rejected by the
translator as outside the PTX signed 32-bit operand contract. It is not
counted as a ptxas rejection. PTX constant expressions remain outside the
literal subset.

## Address-space audit

| Address space | CUDA 13.5.79 ptxas probe on sm_121a | Base-register coverage outside this fixture |
| --- | --- | --- |
| Global | 64-bit accepted, 32-bit ABI rejected | Plain and volatile operations in #670 |
| Generic | 64-bit accepted, 32-bit ABI rejected | Plain and volatile operations in #734 |
| Local | 32-bit and 64-bit accepted | Plain and volatile operations in #692 |
| Constant | 32-bit and 64-bit loads accepted | Loads in #780. Stores are illegal. |

These are scalar syntax probes for the audit. The executable evidence and
coverage count in this patch apply to the noncoherent global load matrix.
See [PTX addresses as operands](https://docs.nvidia.com/cuda/parallel-thread-execution/#addresses-as-operands)
and [noncoherent global loads](https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-ld-global-nc).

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

CPU replay runs with `ctest --test-dir <build> -R '^inline_ptx_global_nc_displacement$' --output-on-failure`.
