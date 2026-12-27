# `rcp_in_range` and `sqrt_in_range`, by themselves

Manual CPU check of two helpers in Sparkplug's `common.cuh`, at the inputs where the PTX ISA leaves them one answer. Everywhere
else they must stop. The code is for this test only: the core and the adapter are unchanged and still stop at both instructions.

**No kernel is compiled, launched or claimed here.** See [what is left out](#left-out-the-k10-kernel).

From the repository root, on Linux with GNU C++17 and Python 3.9 or later:

```sh
python3 tests/in_range/check.py SPARKPLUG_GIT_REPOSITORY
```

It takes about half a minute. Exit 0: everything below behaves as described. Exit 1: anything else.

## What the ISA says

[PTX ISA 9.5](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html), read on 2026-12-27:

| Instruction | Promise for ordinary numbers | Allowed results for one input |
| --- | --- | --- |
| `rcp.approx.ftz.f32` (9.7.3.13) | "The maximum ulp error is 1 across the full range of inputs." | 3 to 4 |
| `rsqrt.approx.ftz.f32` (9.7.3.16) | "The maximum relative error for rsqrt.f32 over the entire positive finite floating-point range is 2^-22.9." | 2 to 5 |

So neither instruction has an exact result to implement, and neither is implemented.

The helpers correct such a result with fused multiply-adds, which the ISA defines to the bit. [in_range.h](in_range.h) runs the
helper's own text once for **every** result the ISA allows:

- **All runs end in the same bits:** that is the answer of any device that keeps to the ISA.
- **They do not, or the input is outside the range the helper is published for** (2^-60 to 2^100): the process stops.

No raw result is computed on the host, chosen or assumed. "1 ulp" is taken in its widest reading, from 1/y and from its
nearest float.

## All significands

| Helper | Significands | One answer | Open: stops |
| --- | --- | --- | --- |
| `rcp_in_range` | 2^23 | 8,388,576 | 32 |
| `sqrt_in_range`, y from 1 to 4 | 2^24 | 16,777,214 | 2 |

- Each single answer is the correctly rounded one, by a comparison in integers. `check.py` lists the open ones.
- That the exponent only scales the answer is checked at all 161 exponents from -60 to 100, for the open significands and about
  a thousand others.
- The sets of allowed results are compared with their definition in 200-digit decimals, for 4,174 inputs.
- Inputs outside the range and each open significand, at several exponents, stop with no output. So do both plain instructions.
- 8 faults in the helpers or in the allowed results are found.

A comment in `common.cuh` says the helpers' bits were checked for every float. That is a measurement on a device, not a promise
of the ISA, so the 34 open cases stay closed here.

## Left out: the K10 kernel

`k_gdp_prep_scan` uses these helpers, but this check says nothing about it. Its producer and consumer warps wait for each other at
different `__syncthreads`. The [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html)
(5.4) has all threads of a block "reach the same `__syncthreads*()` intrinsic call", and marks a call under a condition that is
not uniform as undefined behavior. PTX (9.7.15.1) says the same of an aligned barrier: if the threads do not evaluate the
condition identically, "behavior is undefined". No CPU run can give such a kernel a right answer.

It stays unsupported. That the unchanged kernel stops with no output is checked in [K10 prefill](../k10_prefill/README.md).

## Limits

- No device ran. The answers hold only for a device that keeps to the ISA's bounds.
- No production coverage is claimed.
