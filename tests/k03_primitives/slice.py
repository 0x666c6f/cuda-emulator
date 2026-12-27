"""Compile and link Sparkplug's unchanged k03_linear.cu, k03_batch.cu and k04_fp8.cu, and call them.

    python3 -IB tests/k03_primitives/slice.py SPARKPLUG_GIT_REPOSITORY

Compiling is no evidence for a kernel: the calls below say which of them run and where the others stop."""

from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import tempfile

COMMIT = "daa208b9142bcdd594e85aae89a371ba24d63e94"
CRATE = "crates/sparkplug-cuda"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FLAGS = ("-std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -fno-strict-aliasing -U_FORTIFY_SOURCE "
         "-fno-extern-tls-init -ffp-contract=off").split()
KERNELS = {"linear": ("k03_linear.cu", []), "batch": ("k03_batch.cu", ["-DBATCH"]), "fp8": ("k04_fp8.cu", ["-DFP8"])}
RAN = "1152 values, 0 different, 0 "
PTX = "cuda_emu: an instruction the emulator does not have ("
CALLS = {"batch_mxfp8": (0, RAN, ""), "batch_int4": (0, RAN, ""), "batch_u4": (-signal.SIGABRT, "", PTX),
         "fp8": (-signal.SIGABRT, "", "cuda_emu: the kernel called __trap (")}


def run(*command):
    return subprocess.run([str(c) for c in command], capture_output=True, text=True, timeout=300)


def build(what, *command):
    r = run("g++", *FLAGS, *command)
    if r.returncode:
        sys.exit(f"FAIL {what}\n{r.stderr}")
    print("ok", what, f"({r.stderr.count('warning:')} warnings)", flush=True)


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: slice.py SPARKPLUG_GIT_REPOSITORY")
    with tempfile.TemporaryDirectory(prefix="k03-slice-") as temp:
        out = Path(temp)
        with subprocess.Popen(["git", "--no-replace-objects", "-C", sys.argv[1], "archive", COMMIT,
                               *(f"{CRATE}/{d}" for d in ("kernels", "include", "shim"))], stdout=subprocess.PIPE) as git:
            with tarfile.open(fileobj=git.stdout, mode="r|") as tar:
                tar.extractall(out, filter="data")
        if git.returncode:
            sys.exit(f"FAIL git archive {COMMIT}")
        crate = out / CRATE
        paths = (ROOT / "adapters/sparkplug", ROOT / "emu", ROOT / "emu/include", crate / "kernels", crate / "include", crate / "shim")
        include = [f"-I{p}" for p in paths]
        for name, (source, defines) in KERNELS.items():
            build(f"{source} compiles unchanged", *include, *defines, f'-DSOURCE="{source}"', f"-DREGION={name}_region",
                  "-c", HERE / "kernel.cpp", "-o", out / f"{name}.o")
        build("the slice links", *include, HERE / "slice.cpp", *(out / f"{k}.o" for k in KERNELS),
              ROOT / "adapters/sparkplug/runtime.cpp", ROOT / "emu/cuda_emu.cpp", ROOT / "emu/api.cpp", "-Wl,--no-undefined",
              "-o", out / "slice")
        for mode, (code, stdout, stderr) in CALLS.items():
            r = run(out / "slice", mode)
            if r.returncode != code or not r.stdout.startswith(stdout) or not r.stderr.startswith(stderr) or bool(r.stderr) != bool(stderr):
                sys.exit(f"FAIL {mode}: exit {r.returncode}\n{r.stdout}{r.stderr}")
            print("ok", mode, (r.stdout + r.stderr).rstrip(), flush=True)


if __name__ == "__main__":
    main()
