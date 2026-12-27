# Single-row router tie order

CPU fixture (CTest `router_ties`) for the unpruned case 2 ID assertion in
`router::single_row_gate_matches_the_bf16_gemm`. The reference is
`crates/sparkplug-cuda/tests/router.rs` at Sparkplug
`eff3b1e192c37b7dc3b488ab34ab483c58a8927a`, blob
`ee098793f76204ddd06b47589f47e7d3eb1696f1`, lines 15–17, 94, 114–123 and 151–153.

Fourteen experts share the highest score among 512. The ten smallest tied
IDs win. The frozen 40 bytes below encode `TIED[..10]` as little-endian u32s.

```text
05000000 0d000000 33000000 3d000000 70000000 7d000000 f0000000 fb000000 67010000 f8010000
```

The fault reverses only the tie-break. Expert 511 replaces 5 at rank zero.
The first wrong byte must be at ID payload offset 0, expected 0x05, observed
0xff. The entire faulty payload must also match this prediction.

```text
ff010000 fe010000 fd010000 f9010000 f8010000 67010000 fb000000 f0000000 7d000000 70000000
```

The test-local kernel uses synthetic integer scores (1 for the tied experts,
0 elsewhere) and one emulated thread per expert. It ranks by counting how
many experts precede each one. Both orders run with ID fills 0x5a and 0xa5.
Each run checks the input, 32 guard bytes on each side of both buffers and
all ten IDs. The emulator checks its own shared-memory guard.

This isolates ordering and the top-ten cutoff. It skips BF16 arithmetic,
GEMM, bias and logit calculations, shifted inputs, padded rows, weights,
Groups, pruning and other cases. It runs no consumer kernel or GPU and
establishes no device parity.

Run from the repository root on Linux with GNU C++17.

```sh
out=$(mktemp -d) &&
g++ -std=c++17 -O2 -fno-strict-aliasing -U_FORTIFY_SOURCE -fno-extern-tls-init \
    -ffp-contract=off -Iemu -Iemu/include emu/api.cpp emu/cuda_emu.cpp \
    tests/router_ties/check.cpp -o "$out/check" &&
"$out/check"
```
