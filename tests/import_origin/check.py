"""Which emulator do Sparkplug's own K03, K11 and P1 wrappers read? Preprocesses them against the adapter, builds nothing."""

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ADAPTER, CORE = ROOT / "adapters/sparkplug", ROOT / "emu"
CUDA = "crates/sparkplug-cuda"
WRAPPERS = f"{CUDA}/prototypes/hosttest/emu"  # beside Sparkplug's own emulator headers
UNITS = ("k03_emu.cpp", "k11_emu.cpp", "p1_emu.cpp")
QUOTE, ANGLE = '#include "cuda_emu.h"', "#include <cuda_emu.h>"

# The language and code options of Sparkplug's hosttest/build.rs.
FLAGS = ("-std=c++17", "-O2", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off")

# What each wrapper must have read of the adapter and the core, besides anything else of theirs.
NEEDED = {ADAPTER / "cuda_emu.h", CORE / "ptx_traps.h", CORE / "cuda_builtins.h", CORE / "cuda_emu.h", CORE / "arith.h",
          CORE / "include/cuda_runtime.h", CORE / "include/cuda_fp16.h"}
NEEDED_P1 = {ADAPTER / "mxf4_emu.h", CORE / "mxf4_emu.h"}


class Refused(Exception):
    pass


def require(true, message):
    if not true:
        raise SystemExit(f"import_origin: FAIL, {message}")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(consumer, work):
    work.mkdir()  # never an existing one
    for name in ("home", "tmp", "logs"):
        (work / name).mkdir()
    logs = work / "logs"
    # No CPATH, CPLUS_INCLUDE_PATH or GIT_* of the caller, an empty home, and a git that does not refresh the index.
    env = {"PATH": os.environ["PATH"], "HOME": str(work / "home"), "TMPDIR": str(work / "tmp"), "LC_ALL": "C", "GIT_OPTIONAL_LOCKS": "0"}
    wrappers = consumer / WRAPPERS

    def run(step, *command, cwd=ROOT, text=""):
        command = [str(c) for c in command]
        done = subprocess.run(command, cwd=cwd, env=env, input=text, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (logs / f"{step}.log").write_text(f"cd {shlex.quote(str(cwd))}\n{shlex.join(command)}\n{done.stdout}exit {done.returncode}\n")
        require(done.returncode == 0, f"{step} returned {done.returncode}\n{done.stdout}")
        return done.stdout

    # The pair: both commits, no local change, and the bytes of every file that the adapter pins.
    commit = (ADAPTER / "source.commit").read_text().strip()
    head = run("consumer-head", "git", "rev-parse", "HEAD", cwd=consumer).strip()
    require(head == commit, f"the consumer is at {head}, the adapter wants {commit}")
    require(not run("consumer-status", "git", "status", "--porcelain", "--untracked-files=all", cwd=consumer), "the consumer has local changes")
    emulator = run("emulator-head", "git", "rev-parse", "HEAD").strip()
    require(not run("emulator-status", "git", "status", "--porcelain", "--untracked-files=all", "--", "adapters", "emu"), "the emulator has local changes")
    pinned = {}
    for line in (ADAPTER / "source.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(sha256(consumer / name) == digest, f"{name} is not the pinned file")
        pinned[(consumer / name).resolve()] = digest
    # source.sha256 leaves the wrappers out, so they are held to their blobs in the pinned commit.
    for unit in UNITS:
        have = run(f"{unit}-blob", "git", "hash-object", "--no-filters", f"{WRAPPERS}/{unit}", cwd=consumer)
        want = run(f"{unit}-pinned-blob", "git", "rev-parse", f"{commit}:{WRAPPERS}/{unit}", cwd=consumer)
        require(have == want, f"{unit} is not the file of the pinned commit")
    print(f"pair: emulator {emulator}, consumer {commit}")
    print(f"sources: {len(pinned)} pinned digests and {len(UNITS)} wrapper blobs match")

    paths = [ADAPTER, CORE, CORE / "include", *(consumer / CUDA / name for name in ("kernels", "shim", "include"))]
    search = [word for path in paths for word in ("-I", path)]

    def gate(step, unit, include, *options):
        """The files that GNU cpp reads for this wrapper, or Refused. All of them come from stdin, in the wrapper's own
        directory: there a quoted name and a relative one mean what they mean in the file itself."""
        cpp = ("g++", *FLAGS, *options, *search, "-E", "-H", "-x", "c++")

        # Only the one include first: which file would it take? No wrapper or kernel is read before this is answered.
        said = run(f"{step}-lookup", *cpp, "-o", os.devnull, "-", cwd=wrappers, text=f"{include}\n")
        taken = [(wrappers / name).resolve() for name in re.findall(r"^\. (.+)$", said, re.M) if Path(name).name == "cuda_emu.h"]
        require(len(taken) == 1, f"{step}: the lookup took {taken}")
        if taken[0] != ADAPTER / "cuda_emu.h":
            raise Refused(f"{include} takes {taken[0]}")

        text = (wrappers / unit).read_text()
        require(text.splitlines().count(QUOTE) == 1 and text.count("cuda_emu.h") == 1, f"{unit} does not have {QUOTE} once")
        rule = logs / f"{step}.d"
        run(step, *cpp, "-MD", "-MF", rule, "-MT", "unit", "-o", logs / f"{step}.ii", "-", cwd=wrappers, text=text.replace(QUOTE, include))
        names = shlex.split(rule.read_text().replace("\\\n", " ").split(":", 1)[1])
        read = {(wrappers / name).resolve() for name in names if name not in ("", "-", "<stdin>")}
        sources = {"adapter": set(), "core": set(), "consumer": set(), "system": set()}
        for path in sorted(read):
            if ADAPTER in path.parents:
                sources["adapter"].add(path)
            elif CORE in path.parents:
                sources["core"].add(path)
            elif path in pinned:
                sources["consumer"].add(path)
            elif Path("/usr") in path.parents and consumer not in path.parents:
                sources["system"].add(path)
            else:
                raise Refused(f"{unit} read {path}")
        missing = (NEEDED | (NEEDED_P1 if unit == "p1_emu.cpp" else set())) - read
        if missing:
            raise Refused(f"{unit} did not read {sorted(map(str, missing))}")
        return sources

    def refusal(step, *arguments):
        try:
            gate(step, *arguments)
        except Refused as why:
            return str(why)
        return None

    # As the wrappers are: the quoted name takes the header beside them, whatever the search path says.
    for unit in UNITS:
        step = f"{unit}-quote"
        why = refusal(step, unit, QUOTE)
        require(why == f"{QUOTE} takes {wrappers / 'cuda_emu.h'}", f"{step} was not refused for the sibling: {why}")
        require(not (logs / f"{step}.ii").exists(), f"{step} was preprocessed")
        print(f"{unit}, quoted: REFUSED before the wrapper is read, {WRAPPERS}/cuda_emu.h")

    record, used = {"emulator": emulator, "consumer": commit, "units": {}}, set()
    for unit in UNITS:
        try:
            sources = gate(f"{unit}-angle", unit, ANGLE)
        except Refused as why:
            require(False, f"{unit} with {ANGLE}: {why}")
        used |= sources["consumer"]
        record["units"][unit] = {"wrapper": sha256(wrappers / unit), **{name: {str(p): sha256(p) for p in sorted(files)} for name, files in sources.items() if name != "system"}}
        print(f"{unit}, angle: PASS, {len(sources['adapter'])} adapter, {len(sources['core'])} core, {len(sources['consumer'])} pinned kernel files, {len(sources['system'])} system")
    (logs / "origin.json").write_text(json.dumps(record, indent=1) + "\n")
    unused = pinned.keys() - used
    require(not unused, f"no wrapper read {sorted(map(str, unused))}")
    print(f"pinned files: all {len(pinned)} are read by a wrapper")

    # The control of the second step: the right cuda_emu.h, and a search root that still gives P1 the sibling mxf4_emu.h.
    why = refusal("p1_emu.cpp-iquote", "p1_emu.cpp", ANGLE, "-iquote", wrappers)
    require(why == f"p1_emu.cpp read {wrappers / 'mxf4_emu.h'}", f"-iquote was not refused for the sibling: {why}")
    print(f"p1_emu.cpp, angle and -iquote: REFUSED by its dependencies, {WRAPPERS}/mxf4_emu.h")
    print("import_origin: 3 wrappers on the adapter and core alone, 4 local lookups refused")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 check.py SPARKPLUG_CHECKOUT NEW_DIRECTORY")
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
