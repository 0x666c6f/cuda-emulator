"""Opt-in local CPU checks using a caller-supplied public Sparkplug checkout."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import resource
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "daa208b9142bcdd594e85aae89a371ba24d63e94"
TREE = "f688c6de6ebe4e64ac78c69d02832eeffecf7f20"
# Each check.py owns the comparisons. Also require its complete case roster:
# a skipped check or a successful process with no cases must fail local CI.
FIXTURES = {
    "k05_router": (r"^PASS (\d+) seeds .+ bytes [1-9]\d* sha256 [0-9a-f]{64}$", ["0", "1", "2", "3", "4"]),
    "k06_batch": (r"^(\w+): MATCH$", ["impulse", "window", "edges"]),
    "k06_line": (r"^(\w+): MATCH$", ["single", "impulse", "window", "edges"]),
    "k09_gdp": (r"^ok case (\d+), .+: [1-9]\d* outputs and ", ["1", "2", "3", "4", "5", "6", "7"]),
    "k13_head_post": (r"^K13 launcher and k_head_post, (\d+) cases: MATCH ", ["35"]),
}


def stage(source, dest, env):
    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", "-C", source, *args],
                                       env=env, text=True, timeout=30)

    if not (source / ".git").exists() or Path(git("rev-parse", "--show-toplevel").strip()) != source:
        raise ValueError(f"expected a Sparkplug checkout root at {source}")
    actual = git("rev-parse", "HEAD", "HEAD^{tree}").splitlines()
    if actual != [COMMIT, TREE]:
        raise ValueError(f"expected Sparkplug {COMMIT} tree {TREE}, got {actual}")

    # Copy only tracked inputs. Check the same bytes we write, even for
    # assume-unchanged files. Untracked headers cannot shadow an include.
    crate = "crates/sparkplug-cuda"
    paths = [f"{crate}/{part}" for part in ("kernels", "include", "shim")]
    pins = (ROOT / "adapters/sparkplug/source.sha256").read_text().splitlines()
    paths.extend(line.split()[1] for line in pins)
    entries = git("ls-tree", "-r", TREE, "--", *paths).splitlines()
    if not entries:
        raise ValueError("no Sparkplug sources")
    for entry in entries:
        mode, kind, oid, name = entry.split(maxsplit=3)
        path = source / name
        if mode != "100644" or kind != "blob" or path.resolve() != path or not path.is_file():
            raise ValueError(f"missing or non-regular source: {name}")
        data = path.read_bytes()
        if hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest() != oid:
            raise ValueError(f"changed Sparkplug source: {name}")
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def run(name, source, env, timeout):
    cmd = [sys.executable, "-EB", ROOT / "tests" / name / "check.py", source]
    with subprocess.Popen(cmd, cwd=ROOT, env=env, start_new_session=True,
                          stdout=subprocess.PIPE, text=True) as child:
        try:
            output, _ = child.communicate(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            raise
    print(output, end="", flush=True)
    if child.returncode:
        raise RuntimeError(f"{name} exited {child.returncode}")
    pattern, expected = FIXTURES[name]
    seen = re.findall(pattern, output, re.MULTILINE)
    if "NOT_RUN" in output or "UNRESOLVED DEPENDENCY" in output:
        raise RuntimeError(f"{name}: required launch path unavailable")
    if name == "k13_head_post" and len(re.findall(r"^fill .+ bytes match in both runs$", output, re.MULTILINE)) != 4:
        raise RuntimeError("k13_head_post: missing fill/seed comparisons")
    if seen != expected:
        raise RuntimeError(f"{name}: expected {expected}, got {seen}")


def block_order(value):
    if value in ("ascending", "descending"):
        return value
    match = re.fullmatch(r"seeded:([0-9]+)", value)
    if not match or int(match[1]) > 0xffffffff:
        raise argparse.ArgumentTypeError("expected ascending, descending or seeded:UINT32")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source", required=True, help=f"local Sparkplug checkout at {COMMIT}")
    parser.add_argument("--block-order", type=block_order, default="ascending",
                        help="ascending (default), descending or seeded:UINT32")
    parser.add_argument("fixtures", choices=FIXTURES, nargs="+")
    args = parser.parse_args()
    if not args.source.strip() or len(set(args.fixtures)) != len(args.fixtures):
        parser.error("provide a source and select each fixture only once")

    start = time.monotonic()
    source = Path(args.source).resolve(strict=True)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    with tempfile.TemporaryDirectory(prefix="sparkplug-fixtures-") as tmp:
        env = dict(PATH=os.environ["PATH"], HOME=tmp, TMPDIR=tmp, LC_ALL="C",
                   GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
                   GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="", GIT_TERMINAL_PROMPT="0")
        snapshot = Path(tmp) / "source"
        stage(source, snapshot, env)
        print(f"Sparkplug {COMMIT} tree {TREE}, synthetic CPU checks only", flush=True)
        if args.block_order != "ascending":
            env["SPARKPLUG_EMU_BLOCK_ORDER"] = args.block_order
            print(f"Block order {args.block_order}", flush=True)
        for name in args.fixtures:
            before = time.monotonic()
            print(f"Running {name}", flush=True)
            # K09 reads the six pinned blobs directly with git cat-file.
            run(name, source if name == "k09_gdp" else snapshot, env, 600 - (before - start))
            print(f"Passed {name} in {time.monotonic() - before:.3f}s", flush=True)
    print(f"Passed {len(args.fixtures)} CPU fixtures in {time.monotonic() - start:.3f}s. No parity or certification credit.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"FAIL: {error}")
