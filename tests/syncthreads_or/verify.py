"""Check the spelling and drop nonzero votes from all but the first warp."""

from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "emu"
FLAGS = ["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror", "-ffp-contract=off",
         "-fno-strict-aliasing", "-fno-extern-tls-init", "-U_FORTIFY_SOURCE",
         f"-I{CORE}", f"-I{CORE / 'include'}"]


def scope():
    call = "int f(int x) { return __syncthreads_or(x); }"
    for label, code in [("disabled", call), ("local", "int __syncthreads_or(int x) { return x; }"),
                        ("enabled", call)]:
        opt = "#define SPARKPLUG_EMU_ENABLE_SYNCTHREADS_OR\n" if label == "enabled" else ""
        source = opt + '#include "cuda_builtins.h"\n' + code + "\n"
        r = subprocess.run([*FLAGS, "-fsyntax-only", "-x", "c++", "-"], input=source, capture_output=True, text=True)
        if label == "disabled":
            if r.returncode != 1 or not any("error:" in line and "__syncthreads_or" in line for line in r.stderr.splitlines()):
                raise SystemExit(f"unexpected disabled diagnostic: {r}")
        elif r.returncode:
            raise SystemExit(r.stderr)
        print(label, "passed")


def run(folder):
    source = (CORE / "cuda_builtins.h").read_text()
    marker = "pending |= (p != 0);"
    if source.count(marker) != 1:
        raise SystemExit("missing unique vote update")
    exe = folder / "probe"
    for mutant in (True, False):
        variant = source.replace(marker, "pending |= (threadIdx.x < 32 && p != 0);") if mutant else source
        (folder / "cuda_builtins.h").write_text(variant)
        subprocess.run(["g++", f"-I{folder}", *FLAGS[1:], Path(__file__).with_name("check.cpp"),
                        CORE / "cuda_emu.cpp", CORE / "api.cpp", "-o", exe], check=True)
        r = subprocess.run([exe, "values"], capture_output=True, text=True, timeout=10)
        if mutant:
            failure = "block 0 round 3 thread 0 expected 1 got 0\n"
            if r.returncode != 1 or r.stderr != failure or r.stdout:
                raise SystemExit(f"unexpected mutant result: {r}")
            print("caught first-warp-only mutation:", failure.strip())
        elif r.returncode or r.stderr or r.stdout != "7 launches, 14 blocks, 98 votes, 11200 thread results\n":
            raise SystemExit(f"unexpected original result: {r}")
        else:
            print(r.stdout.strip())


if __name__ == "__main__":
    scope()
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
