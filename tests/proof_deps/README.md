# Transitive project-header depfile evidence

[tools/depfile_evidence.py](../../tools/depfile_evidence.py) is a standalone offline checker for the
project-header portion of the proof provenance key
`transitive_headers_sysroot_codegen_depfiles_archives_objects_maps_and_unique_symbol_resolution`.
It binds one translation unit (`tu`) and one compiler-emitted Make dependency file (`.d`) to an independent
frozen list of canonical project input paths and SHA-256 digests.

It does not modify `tools/proof_manifest.py`, runs no compiler itself, performs no signing or trust admission,
and carries `0/190` kernel coverage credit. It is distinct from consumer adapter import-origin checks and from
prior `proof_manifest` receipt-disjointness checks.

## Run

From the repository root on Linux with Python 3.9+ and GNU C++17 (`NEW_DIRECTORY` must not exist yet):

```sh
TMPDIR="$BUILD_DIR/tmp" timeout --kill-after=3s 90s nice -n 15 \
  python3 -IB tests/proof_deps/check.py "$BUILD_DIR/probe"
```

With an output directory, the test retains the compiler inputs, dependency file, object and frozen
manifest under `probe/retained/`. The summary in `probe/probe_summary.json` includes the command
and evidence digests. Absolute paths in the dependency file refer to this original directory.

Check one preserved compiler `.d` file offline:

```sh
python3 -IB tools/depfile_evidence.py build/unit.o.d \
  --inputs frozen_inputs.json \
  --root /path/to/project \
  --workdir /path/to/compiler_cwd \
  --tu src/unit.cpp \
  --target /path/to/compiler_cwd/unit.o \
  --json
```

When inputs span multiple disjoint checkouts, pass repeatable `--named-root NAME=DIR` (mutually exclusive with
`--root`) and prefix each frozen `path` with `NAME/`.

## Frozen input format

| Field | Content |
|---|---|
| `schema` | `sparkplug-cuda-emulator-depfile-inputs/1` |
| `tu` | Exact object `{"path": "<canonical-relpath>", "sha256": "<64-lowercase-hex>"}` |
| `headers` | Duplicate-free list of `{"path": "<canonical-relpath>", "sha256": "<64-lowercase-hex>"}` |

Duplicate JSON keys, `NaN`/`Infinity` constants, extra fields, non-canonical path segments (leading/trailing `/`,
empty `//`, `.`, `..`, `\`, control bytes), duplicate header paths, and listing `tu` inside `headers` are refused.

## Supported depfile syntax and fail-closed rules

- **Supported:** UTF-8 LF text containing **one** dependency rule `<single-target>: <tu> [<header> ...]`,
  single-backslash line continuations (`\` + LF), and GNU `mkdeps` token escapes `\ ` (space), `\#` (hash), and
  `$$` (literal `$`). Paths with spaces and transitive relative `..` segments inside the declared project root(s)
  are resolved step-by-step without following symlinks and collapsed to canonical project-relative paths.
- **Refused:** empty or multi-rule depfiles (including `-MP` phony header stub rules and concatenated multi-TU
  files), zero or multiple targets, zero prerequisites, first prerequisite not equal to `tu`, `tu` repeated among
  headers, duplicate raw prerequisite tokens, relative targets or prerequisites without `--workdir`, prerequisites
  outside the declared project root(s), missing/extra/changed project headers or TU bytes, target colliding with
  an input or metadata file, symlinks anywhere on root/workdir/depfile/manifest/input paths, and ambiguous Make
  constructs (unescaped `$` variables, `*`/`?`/`[`/`]` wildcards, `#` comments, `;`/`|`/`=`/`::` operators,
  pattern targets, tilde expansion, recipe lines, quotes, CR, NUL, and dangling or unsupported `\` escapes).

Repeated single-value options are refused. Pass the compiler working directory when the
target or any prerequisite is relative. Use a stable, read-only snapshot for offline checks.
A matching file list alone cannot establish that the compiler produced the supplied dependency
file or that the frozen manifest came from a trusted source.

## Missing system-header, link, and runtime evidence

- **System headers and sysroot (`-MMD` boundary):** GNU `-MMD` omits system headers resolved through built-in
  compiler search paths or `-isystem` (for example `<cstdint>`, `<cstddef>`, `<math.h>`, glibc, and libstdc++
  headers). This checker verifies exact equality over non-system project prerequisites only; compiler version,
  target flags, and sysroot headers require separate toolchain/sysroot provenance. Passing an unpinned `-MD`
  depfile with `/usr/include/...` entries is refused as outside the project root rather than silently ignored.
- **Codegen, objects, archives, linker maps, and symbol resolution:** A `.d` file records preprocessor opens for
  one translation unit. It does not bind the emitted `.o` bytes, compiler codegen flags, static archives (`.a`),
  shared libraries (`.so`), linker scripts, linker maps, ABI layout checks, or final symbol resolution.
- **Execution and GPU parity:** Offline depfile verification runs no emulator kernel, consumer route, or physical
  GPU golden check.
