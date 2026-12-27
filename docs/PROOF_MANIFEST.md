# Proof manifest

A consumer lists here, test by test, what was shown about its kernels. Every ID of its ledger has one entry, and an
entry speaks for no other ID. [tools/proof_manifest.py](../tools/proof_manifest.py) checks the file:

```sh
python3 tools/proof_manifest.py manifest.json --ledger ledger.json --artifacts artifacts --target target.json --trust trust --reviewer NAME
```

A manifest cannot accept itself. `device_match` and `complete` need a decision that the named reviewer signed, about
these exact commits and files. Whoever runs the check brings the trust folder and the name: neither comes from the
manifest or its author. A list with plans only needs just `--ledger`.

- `ledger.json` is the consumer's own list. The tool reads its `rows`, an object with one field per ID, each with a
  `scope`, and its `proof_requirements`, which must be the 12 keys below.
- `artifacts` holds every file that a proof names, under its SHA-256. The bytes that a run wrote are in
  `runs/<SHA-256 of the run's record>/<stream>`, one file for each run and stream. A link to the file of another run is
  refused.
- `trust` holds `allowed_signers` and `revoked_keys`, both as `ssh-keygen` reads them, and `revoked_decisions`, with
  one SHA-256 a line. All three must be there, even if nothing was revoked.

## Verifier inputs

For every claim, including a draft or CPU match, supply a trusted `--target` outside the artifacts.
The verifier prepares it from the candidate checkouts, assignment list and ledger independently of the submitted manifest.
It contains exactly these four fields.

| Field | Verifier value |
|---|---|
| `emulator` | Exact commit, tree, api and abi as in the table below |
| `consumer` | Exact name, commit and tree |
| `ledger_sha256` | Hash of the ledger bytes |
| `claims` | Object keyed by ID. Each value contains exactly `axis`, `author` and `selector`. |

A missing assignment or any mismatch stops admission. A successful claim check prints both commit and tree pairs.
The ledger scope defaults to kernel, including `functional`. Only `layout` and `ABI layout only` allow abi,
`CUDA runtime, host comparator` allows comparator, and `abi`, `cli`, `host_only` and `comparator` allow their own axis.
The roster may impose additional kernel requirements. Any other axis than kernel requires an explicit reason for
absent kernels and zero launches. A complete entry always requires the ordinary CPU command.

Use a separate, current trust directory. Register the author and reviewer under distinct literal ASCII principals,
one unique raw Ed25519 public key each. Case variants, shared keys, principal lists, patterns and certificates are
refused. The supported OpenSSH options are quoted `valid-after`, `valid-before` and a single `namespaces` value.
Time and namespace restrictions never exempt a key from the uniqueness check. A missing verifier or missing trust
prevents admission. Test signatures use disposable identities and carry no project approval.

## The file

| Field | Content |
|---|---|
| `schema` | `sparkplug-cuda-emulator-proof/2` |
| `emulator` | `commit`, `tree`, `api`, `abi` |
| `consumer` | `name`, `commit`, `tree` |
| `roster` | `count`; `sha256` of the sorted IDs, each with a line feed behind it; `ledger_sha256`; `kernel_scopes`, the scopes of the ledger that always need a kernel and a device |
| `entries` | One per ID, sorted: `id`, `axis`, `state`, `reason`, `next_gate`, `limits`, `labels`, `proof`, `review` |

No object may have other fields, or a field twice. All of them are for the commits above: a new commit needs new proofs.

| State | Meaning | Proof | Decision |
|---|---|---|---|
| `planned` | Nothing was shown. | | |
| `held` | Nothing may start yet. | | |
| `failed` | Something was shown to be wrong. | | |
| `cpu_match` | The emulator and an independent reference gave the same bytes. | yes | |
| `device_match` | A device gave those bytes too. | yes | yes |
| `complete` | The consumer's ordinary commands also select and pass the test, on the CPU and, for kernels, on the device. | yes | yes |

Only `complete` is counted as such. `reason` is for the first three, `limits` for the others: what the proof does not
show, such as timing. `next_gate` says what comes next, and is null for `complete`.

`axis` is `kernel`, `host_only`, `comparator`, `cli` or `abi`. A test without a kernel may have `"n/a: reason"` in the
places marked below. A `kernel` may not, and an ID with one of the `kernel_scopes` is always a `kernel`.

## Labels

Each has a `state`, which is `not_run`, `pass`, `fail` or `n/a: reason`, and a `receipt_sha256`. No label implies another.

| Label | Receipt |
|---|---|
| `SOURCE_TRACE` | The launches, read from the source |
| `HOST_EMULATOR_PASS` | The record of the run on the emulator |
| `DEVICE_GOLDEN_MATCH` (n/a) | The record of the run on the device |
| `ORDINARY_CPU_ROUTE_PASS` | The record of the ordinary command on the CPU |
| `ORDINARY_CUDA_ROUTE_PASS` (n/a) | The record of the ordinary command on the device |
| `PRODUCTION_COVERAGE` | None: the signed decision. `pass` in `complete`, else `not_run` |

## A proof

| Field | Content |
|---|---|
| `author`, `selector` | Who made it, and the name that selects this one test |
| `source`, `case_sha256` | `path` and `sha256` of the test's file, and the hash of this one test's text, which must be in it |
| `kernels` (n/a), `headers` | `path` and `sha256` of each file. Every `#include "..."` in them must be listed too. |
| `reference`, `reference_run_sha256` | `path` and `sha256` of the independent code, and the record of its run |
| `cases` | Every call in order: `ordinal`, `seed` (an integer or `none: reason`), `scalars`, and the `streams` it uses |
| `inputs` (n/a), `outputs` | The streams |
| `launches` | Every launch in order, read from the source: `case`, `kernel`, `grid`, `block`, `shared_bytes`, `args`. Empty only without a kernel. |
| `refusals` | Every case that must be refused |
| `falsifiers` | Every fault that was put in on purpose |
| `provenance` | The 12 keys |

**A stream** has `name`, `bytes`, `sha256`, `dtype`, `shape`, `strides` and `offset` in bytes, `alias` and `nonfinite`.
`dtype` is `bool`, `u8` to `i64`, `f16`, `bf16`, `f32`, `f64`, or `packed:` and a format, counted in bytes. `alias` is
null, or the `stream` and `offset` where the same memory starts. `nonfinite` is `none` for integers. Otherwise it is
`bits`, if signed zeros, infinities and NaNs are compared bit for bit, or `refused`. An output also has `prefill`, the
bytes in hex that filled it before the run, not all zero, and `guard`, how many bytes before and behind must still have
them. Every kernel output needs prefill and both guards, including aliases. A launch pointer must address the
first logical element directly or through its input alias. Aliases require exact agreement with the input slice
outside the elements. Every output needs a nonempty, nonoverlapping layout and a changed element byte relative
to its prefill or aliased input. Padding alone never counts. Float output checks use little-endian elements.
For packed output formats only the bit comparison policy is supported.

Every kernel case needs a launch or a unique refusal. Each launched case lists at least one output in
`streams`. Only one launched case may list each output. Its own launches must receive that output's first
element pointer. Several launches in the same case can share it. Aliases cannot share output storage
between cases or overlap another output buffer. Each reference, emulator and applicable device run
supplies a separate capture file for each named output, even when two cases produce identical bytes.
A host record witnesses one non-refused test.
Selectors use single spaces and no outer whitespace. Case text must have a unique location, and ranges in
the same source must be disjoint. A program cannot reuse a listed source, header or data stream.

**An argument** is `name`, `stream`, `offset` for a pointer, which must be inside the stream, or `name`, `type`,
`value`. The value is an integer in the range of its type, or its exact bits, such as `0x80000000`.

**A refusal** has the `case`, its `locus` (`wrapper`, `shim`, or `host` without a kernel), `result`, `status_code`,
`message`, `launches_after` and `bytes_written`, both 0, the streams left `intact`, and as `control` a valid case that ran.

**A falsifier** has a `name`, the `defect` it stands for, a `kind` (`compiled_mutant`, `altered_input` or
`altered_record`), what it `breaks`, `predicted` and `observed` with their times, `exit`, `control_exit` and
`record_sha256`. The first difference is `where`, `index`, `expected`, `mutated`: a stream, a byte in it and its two
values in hex, or `dispatch` or `refusals`, a number in that list and two descriptions. The prediction is older and
equal, the changed run fails, and the unchanged one passes. There is one for each of `inputs`, `dispatch` and `outputs`
that the test has. Each difference must belong to its declared category. An output difference must be
inside a logical element, excluding guards and stride gaps. For a kernel, one that breaks `outputs` changes the kernel or its input, not only a record.

**Provenance** has `path`, `sha256` and `class` for each key. A decision needs `RETAINED_SUFFICIENT` everywhere. In
`cpu_match` a key may be open: `RECONCILABLE_OFFLINE` or `NEEDS_SCOPED_LIVE_WITNESS`, with or without a file.

| Key | Note |
|---|---|
| `CPU_and_device_ELFs_loaded_libraries_and_cubin_SASS` | build |
| `actual_mutation_control_receipts` | |
| `clean_checkout_before_after_and_all_producer_digests` | build |
| `device_capture_producer_driver_hardware_raw_guarded_outputs` | n/a |
| `exact_ID_full_roster_ordered_shapes_seeds_ordered_args_and_raw_inputs` | |
| `independent_scalar_oracle_and_cpu_raw_outputs` | |
| `independent_target_receipt_and_revocation_check` | |
| `normalized_pointers_layout_aliases_strides_launch_topology` | n/a |
| `occupied_private_lock_live_positive_and_uncovered_no_execution` | n/a |
| `pinned_selector_launcher_wrapper_allowlist_and_proof` | build |
| `target_specific_vendor_toolchain_version_arch_flags_environment` | build |
| `transitive_headers_sysroot_codegen_depfiles_archives_objects_maps_and_unique_symbol_resolution` | build |

Tests may use the same build. Each ID needs a distinct receipt for each build key, even when two IDs
use the same program. A receipt belongs to one ID and one purpose. Its SHA-256 cannot also identify
a source file, kernel, header, reference, input or producer program anywhere in the manifest, in either
entry order. Changing a path does not change the digest. Records, cases, selectors and decisions remain
specific to one ID.

## A run

The record of a run is a JSON file: `schema` (`sparkplug-cuda-emulator-run/1`), `id`, `side`, `emulator`, `consumer`,
`selector`, `command`, `host`, `producer_sha256`, `started_utc`, `finished_utc`, `exit`, `passed`, `skipped`, `streams`,
`launches`, `refusals`. `side` is the label it is for, or `REFERENCE`. The commits, selector, stream hashes, launches and
refusals must be those of the manifest, and exactly one test ran and passed. The reference has null `launches`. The two
ordinary commands have null `streams`, `launches` and `refusals`. Each program hash has one role across
the entire manifest, including all ordinary routes. A reference program serves only as a reference.
An ordinary CPU command can share its program with the emulator, and an ordinary CUDA command
can share its program with the device run. The two roles cannot share a program across any IDs.

Times look like `2026-01-31T12:00:00Z`.

## A decision

```sh
python3 tools/proof_manifest.py manifest.json --ledger ledger.json --artifacts artifacts --target target.json --decision ID > decision.json
ssh-keygen -Y sign -f KEY -n sparkplug-cuda-emulator-decision/2 decision.json
```

The first command checks an entry whose `review` is null and prints what a decision on it is about: ID, state, commits
and trees, ledger, case, every file behind it, axis, selector, all n/a reasons and the hash of the entry.
The decision uses `sparkplug-cuda-emulator-decision/2` and lasts at most 31 days from issue. The reviewer looks at the evidence, fills in
`verdict` (`accepted`), `reviewer`, `issued_utc` and `expires_utc`, and signs. Both files go to the artifacts, and
`review` gets `decision_sha256` and `signature_sha256`.

The check refuses a signature of anyone else, or of an author who is the reviewer or has the reviewer's key; a decision
about another commit, tree, file or entry; one that is older than the last run, expired or revoked; and a revoked or
expired key.

## What the check cannot see

It compares files with what is written about them. It does not run a kernel or look into the two commits, and it cannot
know whether a record is true, a time is right, an `n/a` is fair, a build used other files, or an author gave another
name. It cannot know whether the trust folder is up to date. The reviewer signs for the first group, and whoever runs
the check answers for the trust folder.
