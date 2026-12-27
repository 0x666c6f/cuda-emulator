# K11: a draft's KV row and its extended selection

Manual CPU check of `SPK_DSA_EXTEND`, the K11 call a drafter makes from its second pass on. The call stores the draft's key and
value as one FP8 KV row and extends the selection of the committed row with the positions drafted since. Sparkplug's unchanged
`k11_dsa.cu` runs through its own launcher, `spk_k_dsa_index`, and [check.py](check.py) says what every byte has to be. Every
input is synthetic.

From the repository root, on Linux with GNU C++17 and Python 3.9 or later:

```sh
python3 tests/k11_extend/check.py --mutate SPARKPLUG_GIT_REPOSITORY
```

It reads five files at Sparkplug commit `daa208b9142bcdd594e85aae89a371ba24d63e94`, holds them against
`adapters/sparkplug/source.sha256` and changes none. It takes a few seconds. `--sanitize` builds with
UndefinedBehaviorSanitizer. Exit 0 means everything below is as described.

## What is compared

35 cases, each with three thread schedules. All of `sel` and all of every slot's KV image must match, so a stray write
shows. Inputs, page tables, control blocks, slot records and the guards around them must not change.

- **Selection:** contexts shorter than, equal to and longer than the top-k, the first token, each row of the window as the commit
  row, 1 to 32 drafts.
- **Place:** flat slots, page tables, both sides of a page boundary, a record number past 32 bits, the last KV layer and the last
  position of the capacity, batches of 1, 2 and 16 entries.
- **Values:** head dimensions 4 to 256 (one and two scale groups), the largest magnitude in each warp and on each side of
  448 x 2^n, ties, E4M3 and BF16 subnormals, both zeros, quiet NaNs and infinity.
  The 35 cases use quiet NaNs only. Signaling NaNs are tested separately in [float_extrema](../float_extrema/README.md).

The oracle takes the smallest normal power of two at or above the largest magnitude / 448, then the nearest entry of a table of
the 127 finite E4M3 magnitudes, ties to the even code. It works on rationals. There is no tolerance. The rule was read from
`sparkplug-core/src/reference/k11.rs`; the Rust reference is not run.

## Controls

- **13 copies of the source with one mistake each** must give exactly the wrong bytes the oracle predicts for that mistake.
- **A 32-bit record number** must stop the process.
- **A missing barrier** before the store must change some launch. Which one depends on the schedule, so no bytes are predicted.

## Refusals

- **24 calls outside the contract** return the published status and message, with nothing launched and nothing written.
- **The kernel declines to store** at or past the capacity, in a KV layer the slot does not have and on a page that is not
  mapped. It still extends the selection. The Rust reference returns an error for these calls instead.
- **A launch of any other kernel** stops the process. This check says nothing about K11's append, scan or top-k.
- **Another version of a source file** is refused before a build.

## Limits

- A commit row outside the window is not run. The reference rejects it. The launcher does not check it, and the kernel
  would read past the selections.
- `griddepcontrol` has no effect on the emulator, so the order against the launch before this one is not checked.
- The FP32 divisions are the host's, correctly rounded, which is nvcc's default. A build with fast math is outside this check.
- No GPU result, no speed, and no claim about a coverage ledger.
