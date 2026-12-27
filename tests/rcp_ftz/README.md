# Reciprocal at the flush-to-zero boundary

Manual Linux CPU check for the raw instruction `rcp.approx.ftz.f32`, independent of the corrected helpers.
Run from the repository root with GNU C++17 and Python 3.

```sh
python3 -IB tests/rcp_ftz/check.py SPARKPLUG_GIT_REPOSITORY
```

## Documented contract

[NVIDIA PTX ISA §9.7.3.13](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-rcp)
specifies the approximate reciprocal, special values and sign-preserving flush of subnormal inputs and results.
For the explicit FTZ form on sm_20 and later, both signs of zero and subnormal input lead to infinity of that
sign. Infinities give zero of the same sign. NaNs give NaN. Only the class is checked, including for signaling
inputs. The reciprocal table supplies no specific payload or sign for these results.

The stated maximum error is one ULP (a unit in the last place). This is an accuracy limit, not a prescription
for selecting bits. In particular, applying a one-ULP check directly to a flushed zero against an unflushed real
reciprocal would conflate two different operations.

## Scope of the model

For a finite normal input, construct a conservative set **before** output flushing. Include both binary32
values within one spacing of the mathematical reciprocal and the nearest-even result with its adjacent
encodings. Here spacing is that of the exact result's binade, floored at 2^-149. At an exact power of two
above the minimum normal, the step immediately below is half as large. This union is a testing convention.
The instruction text does not enumerate permitted encodings or specify an implementation's approximation
at the transition. Collapse subnormal candidates to signed zero, then remove duplicates. Membership does
not certify a hardware result. No candidate is chosen as the result of the instruction.

| Input magnitude in hex | Magnitudes retained by this model after FTZ |
| --- | --- |
| 7e7fffff | 00800000, 00800001, 00800002 |
| 7e800000 (2^126) | 00000000, 00800000, 00800001 |
| 7e800001 | 00000000, 00800000 |
| 7e800002 | 00000000 |

The C++ test computes integer quotients. The Python reference searches the binary32 encoding space with exact
fractions, compares distances and checks the full sets for both signs. The vectors sample all normal exponents
and both sides of the transition. Six altered reports test overclaiming, lost signs and missed flushing.
The checker reuses the four pinned consumer blobs and build settings from [in_range](../in_range/README.md).
It also calls the original helper solely to confirm the unmodified adapter stops at the raw assembly statement.
No emulator implementation, P11 edits, cache hints, kernels, GPU comparison or production coverage.
