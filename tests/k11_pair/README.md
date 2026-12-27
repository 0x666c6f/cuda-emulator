# The CPU packet of the K11 scan and selection

[tools/k11_pair.py](../../tools/k11_pair.py) checks the packet of one test, `dsa::the_scores_of_the_scan_are_the_references_sums`, for one
pair: Sparkplug `daa208b9` and the emulator that its `hosttest_standalone/build.rs` pins, `3618e8c6`. A packet of any other pair is stale.

```sh
python3 -I tools/k11_pair.py MANIFEST.json --ledger LEDGER.json --artifacts DIR --consumer CHECKOUT --emulator CHECKOUT --author NAME [--scores-only]
```

It exits 0 with a summary or 1 with the first thing that is missing, stale or different. It compiles nothing, runs no kernel, signs
nothing and does not change the coverage: a packet that passes is a `cpu_match` that still needs the review of
[PROOF_MANIFEST.md](../../docs/PROOF_MANIFEST.md), the ordinary CPU and CUDA routes, the device and a signed decision.

`tools/proof_manifest.py` runs first and checks the form of the proof. Then this must hold:

| Part | Rule |
|---|---|
| Pair | Commits, trees, API, ABI, roster and ledger are the pinned ones, and the consumer's `build.rs` names the emulator commit. Sources are read from Git objects, not from a working tree. |
| Calls | Exactly 24 calls in order and 48 launches, a scan and a selection for each: kernel, grid, block, shared bytes, 15 pointers and 20 scalars in the order of `DsaP`. `scalars` of a case are `idx_dim`, `idx_heads`, `entry_rows`, `rows` and `sm_count`. |
| Bytes | Each input, score and selection equals what this tool computes from the rules in `scan_scores.rs`. A reference that agrees with a wrong run does not help. |
| Outputs | Guards of 128 bytes on both sides. Scores and their guards start as `3412c07f`, the guards of selections as `a5`. See below for what the packet shows of this. |
| Controls | An altered input, a compiled mutant that changes an output, a changed launch record, a changed guard, and a wrong commit for each side. The records are the changed bytes and are compared again. |
| Build | Both checkouts clean before and after, different ELF programs for the reference, the emulator run and a mutant, runs between the two looks, and compiler flags that keep the arithmetic. Of flags of one kind the last counts. |
| Closure | Every file of every depfile, with the bytes of the two commits. Nothing stands in for a pinned file, except in the mutant. The reference shares no object with the emulator run and reads neither the kernel nor the emulator. |

`slot` streams have the offset of the keys where the test has an address.

The compiled mutant is mandatory, with its program, closure, hash and changed output. `tools/proof_manifest.py` also takes an altered
input that changes an output. Such a control may be in the packet, but here it does not replace the mutant, because it does not show
that a wrong kernel is found. Every listed mutant must change a score or a selection, not only a guard or something else.
`controls_that_change_an_output` in the summary names the kinds.

The provenance keys for the device stay open here. `tools/proof_manifest.py` allows a closed one, and this tool refuses it, because a CPU
packet cannot close it.

## Outputs before the run

`prefill` is only a declaration, and `a5` is what this tool asks for. A run that writes every selected position leaves no trace of
what was there. So an output can have an `alias` with offset 0 to an input that is its whole buffer before the run, guards included.
Launches can point to either name. The guards of the saved buffer must have their fill, scores must be `3412c07f` throughout, and the
selected positions must start as one repeated byte, which need not be `a5`.

`outputs_before_the_run` in the summary says `saved`, or `unverified` if a call has no saved buffer. The selection fill that it names
comes from the saved bytes, never from `prefill`. It also counts the selected positions whose right value is what the buffer already
had: a kernel that does not write them looks correct. With a zero fill these are 136 of 20736, and the selections are `unverified`
although they are saved. With `a5` there are none. This is a limit for the reader and refuses nothing.

## Scores only

`--scores-only` is for a packet that says nothing about the selections. It is off by default, and a packet passes in one of the two
ways, never in both. All rules above stay, with these differences:

- The outputs are the 24 score buffers. A selection that is an output refuses the packet.
- Each `sel` pointer goes to an input: the whole selection buffer before the run, guards included, all `a5`. It is no evidence of what
  the kernel selected, and no control may name it as an altered input.
- Every score buffer must have its saved buffer from before the run.
- As only scores are outputs, the compiled mutant must change a score, and the guard control is in a guard of scores.

Both launches of each call are still compared. The summary has the `scope` `scores only`, no `selection_sha256`, and lists the
selections as missing. It is not a review of the selections, and it is still a `cpu_match` with `certified` 0.

## Documents

Six keys of `provenance` name a JSON file with the schema `k11-pair/1` and exactly these fields:

| Key | Fields |
|---|---|
| `clean_checkout_before_after_and_all_producer_digests` | `before`, `after`: `utc`, `consumer`, `emulator`, each with `commit`, `tree`, `changed` (`[]`). `producers`: SHA-256 of `REFERENCE`, `HOST_EMULATOR_PASS` and `MUTANT`. |
| `pinned_selector_launcher_wrapper_allowlist_and_proof` | `selector`, `launcher`, `wrapper`, `files`: path to SHA-256 of the seven files in `PINNED`. |
| `target_specific_vendor_toolchain_version_arch_flags_environment` | `compiler`, `version`, `arch`, `flags`, `environment`. |
| `transitive_headers_sysroot_codegen_depfiles_archives_objects_maps_and_unique_symbol_resolution` | `roots`: `consumer`, `emulator`. `workdir`. `files`: absolute path to SHA-256. `programs`: for each producer `sha256` and `units`, each with `source`, `object_sha256`, `depfile_sha256`. |
| `CPU_and_device_ELFs_loaded_libraries_and_cubin_SASS` | `programs`, `loaded`: path to SHA-256, `cubin` (`null`). |
| `actual_mutation_control_receipts` | `mutant_sha256`. `guard`: `where`, `index`, `expected`, `mutated`, `exit`, `control_exit`, `record_sha256`. `wrong_commit`: one for each side with `side`, `exit`, `control_exit`, `record_sha256`, whose record is the pair that was refused. |

## Limits

- An altered input that changes an output shows the changed output, as in `tools/proof_manifest.py`. Which input was altered is in `defect`, for a person to read.
- System headers, libraries, compiler, link and the fact that a program ran are recorded, not checked. The summary lists them and every private file, for a person to read.
- The Rust test fills the selections with zero and has no guard before a buffer, so a tap on that route cannot give this packet. It needs a driver with guarded buffers, which can start the selections as zero if it saves them.
- Depfiles are those of GNU C and C++. The reference is a C or C++ program.
- g++ can name a header twice in one depfile. The two names count as one file.
- Paths are normalized as text; symbolic links are not followed.

[tests/test_k11_pair.py](../test_k11_pair.py) has only synthetic commits, programs and runs, and is no evidence for the kernel.
