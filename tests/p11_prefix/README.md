# Prefix and suffix of a 40-token sequence

A small kernel copies the first tokens of a made-up sequence to one buffer and the rest to another, on
the CPU emulator. The checker compares every byte. The splits 1, 17 and 39 and the length 40 are those of
Sparkplug's `e2e::p11_prefilling_a_generated_prefix_continues_like_decode_on_the_device`. Nothing else is:
the kernel is written for this fixture, and Sparkplug has no such kernel.

**Status:** run once, on 2026-12-27, on top of commit `f03d762f6ffded8dcff38ea18bbb8dd3c4bf56aa` (Linux aarch64,
g++ 13.3.0, Python 3.12.3). All 3 clean launches matched and all 3 faults were rejected as predicted. It has not
been run on x86-64, and CI does not run it.

## Run

Linux, GNU C++17 and Python 3.8 or later, from the root of this repository:

```sh
out=$(mktemp -d) &&
nice -n 15 g++ -std=c++17 -O2 -ffp-contract=off -fno-strict-aliasing \
  -U_FORTIFY_SOURCE -fno-extern-tls-init -Iemu -Iemu/include \
  emu/api.cpp emu/cuda_emu.cpp tests/p11_prefix/launch.cpp -o "$out/p11_prefix" &&
nice -n 15 python3 -B tests/p11_prefix/check.py "$out/p11_prefix"
```

It is a manual check. CMake and CTest do not know it.

## What is compared

The sequence is the bytes 0 to 159, four to a token. The tokens are opaque 32-bit words, not IDs of a
vocabulary. One grid has 2 blocks of 32 threads, so position 32 is the first one of the second block.

All launches use one arena of 736 bytes. Everything outside the sequence is 0xEE before the launch.

| Bytes | Content |
| --- | --- |
| 0–63, 224–287, 448–511, 672–735 | guards |
| 64–223 | sequence |
| 288–447 | prefix slot |
| 512–671 | suffix slot |

Afterwards the sequence, the guards and the unused end of each slot must be as they were. End offsets
below are exclusive.

| Split | Prefix, 288 to | Suffix, 512 to | First suffix byte | With the fault | Wrong bytes |
| --- | --- | --- | --- | --- | --- |
| 1 | 292 | 668 | 0x04 | 0x00 | 156 |
| 17 | 356 | 604 | 0x44 | 0x40 | 92 |
| 39 | 444 | 516 | 0x9c | 0x98 | 4 |

The fault, `early`, reads the suffix from one token too early, at `split - 1`. Its length stays right, and
so do the prefix, the sequence and the guards. The checker holds the faulty arena to its predicted bytes too.
The expected ranges are literals in [check.py](check.py); the launcher does not have them.

No fault damages a guard, so a pass does not show that the guard comparison would catch one.

## What a pass does not show

Not that the Sparkplug test passes, nor any part of it. That test was read, not run, at commit
`eff3b1e192c37b7dc3b488ab34ab483c58a8927a`, `crates/sparkplug-cuda/tests/e2e.rs`, blob
`9b50845ebb865e14de5f424f43846718b085c9ac`:

- It compares tokens that the engine generates, for two recipes, behind a prompt of 90 tokens. Here nothing is
  generated: the 40 words are fixed, and prefill, decode, KV state and sampling do not take part.
- Its slices are Rust slices on the host. No kernel makes them.
- Its kernel launches are unknown. No run of it has been recorded, and its default of two drafts makes the rows
  of the decode steps depend on the drafts.
- By the source, the last token of the longer prompt goes to the first decode step, not to the prefill
  (`crates/sparkplug-core/src/engine/admit.rs`, `prefilled`). So the splits prefill 0, 16 and 38 generated tokens.
- It does not ask for `ignore_eos` or check that the first answer has 40 tokens. That there are 40 is
  an assumption here.
