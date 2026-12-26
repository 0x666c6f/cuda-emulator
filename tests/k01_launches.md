# K01 lookups of a 150-token prompt

[k01_launches.py](k01_launches.py) runs Sparkplug's K01 kernel (the embedding lookup) on the CPU
emulator and compares its output bytes with frozen ones. It is a manual check: CMake, CTest and the
emulator do not know it, and it changes none of their files.

## Input from outside

The kernel is not in this repository. The first argument is the root of a Sparkplug checkout:

| What | Pin |
| --- | --- |
| Sparkplug commit | `eff3b1e192c37b7dc3b488ab34ab483c58a8927a` |
| `crates/sparkplug-cuda/kernels/k01_embed.cu`, SHA-256 | `822fd83d77c1e3ce8b56633ef826a4ab27644c40bc6a6f130f7494d8e94e65b1` |

The script only reads that checkout. It stops when the kernel, one of the files in its `SOURCES` or a
file in [the adapter's list](../adapters/sparkplug/source.sha256) has another digest. It does not look
at the commit; the first command below does, for all tracked files of the checkout. This commit is not the adapter's `source.commit`; the files of
the adapter's list are the same in both.

## Run

Linux, GNU C++ with C++17 and Python 3.8 or later; so far run only with g++ 13.3 and Python 3.12 on aarch64. From the root of this repository, with
`SPARKPLUG_ROOT` set to the Sparkplug checkout:

```sh
git -C "$SPARKPLUG_ROOT" diff --quiet eff3b1e192c37b7dc3b488ab34ab483c58a8927a &&
  python3 -B tests/k01_launches.py "$SPARKPLUG_ROOT" --falsify
```

Without `--falsify` it runs only the unmodified kernel. With it, it also builds 11 broken copies, one
at a time. Programs, copies and captures go to a temporary folder that is deleted at the end; keep the
output if you need a record. A good run has exit status 0, `MATCH` for the unmodified kernel and, as its
last line, `11 of 11 faults caught at the predicted place`. The compiler warns about unused names in
Sparkplug's headers.

## What is compared

Four launches, each on its own: 64, 64 and 21 rows with `ids`, then one row whose token comes from the
control block. The table and the token IDs are made up. The expected row is the table row of its token,
three times. Each launch runs twice, with the output and its guard bytes filled with 0xEE and with 0x11 before it.
[frozen_byte_compare.py](frozen_byte_compare.py) compares both runs with the expected bytes, whose
SHA-256 is a literal in the script, and with each other. The bytes around the output must stay as they were.

## What a pass does not show

- Not that `parity::chunked_prefill_meets_its_tolerance` passes, or that it makes these launches. The row
  counts were read from Sparkplug's source; no run of that test has recorded them.
- Nothing about the drafter's K01 launches, later decode steps, other kernels, the engine, a GPU or speed.

Where the row counts come from, in `crates/sparkplug-core/src` at the commit above: the length of a pass is
`HostStatePool::prefill_pass_rows` (`state.rs:1901-1909`). The first decode step has one row because
`plan.window()` is 1 (`engine/step.rs:1092-1094`, `engine/batch.rs:341-346`), and its token is set in
`engine/admit.rs:640`. The script pins neither `state.rs` nor `engine/batch.rs`; the first command covers them.

Two notes on the faults:

- `next token's row` reads the next row of the table, not the token at the next position. IDs that are off by
  one position are not among the faults.
- `control block read in a prefill` reads places 0 to 63 of an array of eight. The bytes stay inside the control
  block, but C++ leaves such an access undefined. The first wrong cell comes from row 0, which is in bounds.
