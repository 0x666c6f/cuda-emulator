# Draft logit ranges

Run `python3 tests/shadow_draft/check.py` from the repository root on Linux
with GNU C++17 and Python 3. The script compiles a temporary CPU producer
and checks its binary output in the same process environment.

Each of two rows contains 512 FP32 logits followed by 64 scratch floats.
Relative to the first logit, the payloads occupy bytes [0, 2048) and
[2304, 4352). Three emulator launches per case write the source, gather
the payloads and repeat the gather with an intentionally short pitch.
Each launch uses two blocks of 32 lanes and zero dynamic shared bytes.
Each buffer has 16 guard words at either end. The reader checks every
native-order FP32 byte, including both scratch regions and all guards.

| Input | Correct gather | Control using a 512-float pitch |
| --- | --- | --- |
| All positive zero | All zero | All zero |
| Only source word 1087 is +1 | Packed word 1023 is +1 | Misses the last logit |
| Only words 512 through 575 are negative infinity | All zero | Leaks 64 scratch words |
| Consecutive values 1 through 1152 | 1 through 512, then 577 through 1088 | Second row starts at 513 |

The first three layouts follow Sparkplug `crates/sparkplug-cuda/src/shadow.rs`
at `eff3b1e192c37b7dc3b488ab34ab483c58a8927a` (lines 155–160 and 980–1009).
The ramp distinguishes every position. This optional synthetic fixture tests
range selection only. It does not execute the Rust judge, a model or a GPU,
and provides no production parity or performance evidence.
