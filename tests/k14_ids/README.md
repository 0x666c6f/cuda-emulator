# Four K14 sampler inputs on CPU

From the emulator root, use a local Git repository containing Sparkplug
`daa208b9142bcdd594e85aae89a371ba24d63e94`. Requires a little-endian Linux
host with Python 3.12, GNU C++17 and rustc 1.85.1 or compatible on PATH.
Use `--rustc /absolute/path/to/rustc` to select the compiler.

```sh
timeout -k 3s 120s nice -n 15 python3 -IB tests/k14_ids/check.py "$SPARKPLUG" --mutate
```

This optional fixture imports only the K14 weight check's source pins, build
switches and helpers. It runs no other suite. All temporary builds are serial.
The runner hashes 13 Sparkplug blobs and checks the ordered input bytes of
each group. The Rust executable builds the cases from pinned source spans in
`crates/sparkplug-cuda/tests/sample.rs`. There is no Cargo or CUDA build.
The C++ probe gets only the inputs. It uses the two original launchers with
the adapter's rounded arithmetic switches, fsub header and GNU noinline.
Each group must match the independent Rust output byte for byte.

| sample.rs | New input scope | Expected result |
| --- | --- | --- |
| 148–198 | Seed 11, five successive 2^20-logit batches and six FP32 pins | All 5,242,886 binary64 words from Rust weight or exp64 |
| 344–359 | Six invalid parameter pairs and temperature zero | Scalar first maximum, token 1. Fault flag 4 on the first six and 0 on the last |
| 299–341 | Two 5,000-logit rows, 2,048 and 2,049 kept of 3,000, stale overflow at caps 16, 17 and 0 | Rust bounded draws, overflow and chain commit |
| 475–522 | Seed 77, six widths through 262,145, six cases each, 72 rows | Rust bounded greedy pick and direct scan, including NaNs, negative infinity and signed zeros |

The reference uses the original Rust scalar functions and control serializer.
The chain stores its path in Vec instead of SmallVec. The fixture supplies
the full-logit dispatch and applies the invalid-call rule from the test,
since the Rust backend rejects those six parameters. The probe checks every
token, all 512 control bytes per sample call via the runner, logit immutability,
guards and the scratch slots written with a synthetic budget of 64 SMs.
A truncated input must abort with the read diagnostic.

With `--mutate`, one additional build of temporary copies introduces four
faults. Four separate inputs must yield their predicted wrong byte streams.
They detect an early exponential cutoff, lost fault flag, ignored custom cap
and lost first-NaN preference. Other crashes and timeouts fail the check.

This is synthetic launcher evidence. It does not exercise the complete Rust
backend, CUDA hardware, the other three sample tests or production workloads.
