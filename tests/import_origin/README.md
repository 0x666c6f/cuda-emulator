# Adapter origin

Sparkplug's K03, K11 and P1 wrappers say `#include "cuda_emu.h"`, and Sparkplug's own `cuda_emu.h` lies beside them.
A quoted name takes the header beside the file first, whatever `-I` says. So a build can name this adapter on its
include path and still test the local emulator. This check asks GNU cpp which files the wrappers read.

## Run

GNU C++17, Git and Python 3.8 or later, from a Git checkout of this repository. Give a clean Sparkplug checkout at the
commit in [source.commit](../../adapters/sparkplug/source.commit), and a directory that does not exist yet:

```sh
nice -n 15 python3 -IB tests/import_origin/check.py "$SPARKPLUG_ROOT" "$(mktemp -d)/work"
```

It is a manual check. CTest and CI do not run it. It writes only to the new directory, which keeps a log of each step,
the dependency files and `origin.json` with the digest of each adapter, core and kernel file read.

## What is compared

- **Pair:** the Sparkplug commit, no local change on either side, and every digest in
  [source.sha256](../../adapters/sparkplug/source.sha256). That list leaves out the three wrappers, so they are compared
  with their blobs in the pinned commit.
- **Lookup:** before a wrapper or a kernel is read, cpp gets the one include line alone, in the wrapper's directory. If
  it takes any file but the adapter's `cuda_emu.h`, the wrapper is refused.
- **Dependencies:** then cpp gets the whole wrapper, and its dependency file must name only the adapter, the core, pinned
  Sparkplug files and `/usr`. The adapter's and the core's headers must be there, for P1 also both `mxf4_emu.h`. Together
  the wrappers must read every pinned file.
- **Refused:** each wrapper with its quoted include, by the lookup. P1 with angle brackets and `-iquote` on the wrapper
  directory, by the dependencies: its `mxf4.cuh` then takes the `mxf4_emu.h` beside the wrappers.

## How a wrapper gets the adapter

The check changes `#include "cuda_emu.h"` to `#include <cuda_emu.h>` in memory and passes the text to cpp on stdin. The
working directory is the wrapper's own, so `../../../kernels/k03_linear.cu` still resolves. The include path is the one in
the [README](../../README.md): adapter, core, core stubs, then Sparkplug's `kernels`, `shim` and `include`. No header is
added and no Sparkplug file is changed.

Two other ways do not work here:

- `-iquote` on the wrapper directory comes before every `-I`, for the kernels' includes too. That is the P1 control.
- `-I-` also stops the core's headers from finding each other: `"cuda_emu.h"` in `emu/cuda_builtins.h` would be looked
  up on the path, where the adapter's is first. It is obsolete in GCC as well. The check does not run it.

## What a pass does not show

- Nothing is compiled, linked or run: no result of a kernel, and no word on the Rust tests.
- It covers this include line and this path. A consumer's own build can differ, and has to be checked by its own
  dependency files.
- `adapters/sparkplug/runtime.cpp` is not preprocessed. One compiler takes part.
