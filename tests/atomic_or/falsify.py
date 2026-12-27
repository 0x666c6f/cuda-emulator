"""Reject three broken atomicOr implementations at their first wrong word."""

from pathlib import Path
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
EMU = HERE.parents[1] / "emu"
GOOD = "__atomic_fetch_or(word, mask, __ATOMIC_RELAXED)"


def verify(folder):
    core = folder / "emu"
    shutil.copytree(EMU, core)
    header = core / "cuda_builtins.h"
    text = header.read_text()
    if text.count(GOOD) != 1:
        raise SystemExit("expected exactly one unsigned OR update")
    flags = ["g++", "-std=c++17", "-O2", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE",
             "-fno-extern-tls-init", "-ffp-contract=off", f"-I{core}", f"-I{core / 'include'}"]
    obj = folder / "scheduler.o"
    subprocess.run([*flags, "-c", core / "cuda_emu.cpp", "-o", obj], check=True)

    def check(label, expression, expected):
        exe = folder / label
        header.write_text(text.replace(GOOD, expression))
        subprocess.run([*flags, HERE / "check.cpp", obj, "-o", exe], check=True)
        r = subprocess.run([exe, "scalar"], capture_output=True, text=True, timeout=10)
        if r.returncode != int(bool(expected)) or r.stderr != expected or r.stdout:
            raise SystemExit(f"{label}: exit {r.returncode}, stdout={r.stdout!r}, stderr={r.stderr!r}")
        print(label, r.returncode, r.stderr.rstrip())

    check("omit", "*word", "step 0: old 40000002 stored 40000002\n")
    check("post", "__atomic_or_fetch(word, mask, __ATOMIC_RELAXED)", "step 0: old c0000007 stored c0000007\n")
    check("xor", "__atomic_fetch_xor(word, mask, __ATOMIC_RELAXED)", "step 1: old c0000007 stored 40000002\n")
    check("original", GOOD, "")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        verify(Path(tmp))
