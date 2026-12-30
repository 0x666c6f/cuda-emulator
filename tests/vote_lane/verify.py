# SPDX-License-Identifier: Apache-2.0
"""source.py with the emulator as it is and with one unsafe fault in it each, and then check.cpp the same way with faults that are safe to run.

    python3 -IB tests/vote_lane/verify.py

No program is built with an unsafe fault: only its text is read."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FLAGS = ["-std=c++17", "-O2", "-ffp-contract=off", "-fno-strict-aliasing", "-fno-extern-tls-init", "-U_FORTIFY_SOURCE", "-fno-lto", "-fno-ipa-icf", "-pthread"]
# What cuda_emulator::races gives the files of a program.
CHECKED = ["-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset", "-DCUDA_EMU_SHARED_RACES"]
CASES = 107
GUARD = '  if (!B.cur || B.cur->state != RUN) stop("a warp instruction outside a running lane");\n'
COPY = "  if (n) memcpy(f->lane.in, in, 4 * n);\n"
HEAD = "inline Lane& warp_op(WarpFn fn, const uint32_t* in, uint32_t n) {\n"
WARP_OP, BUILTINS, SCHEDULER = "cuda_emu.h", "cuda_builtins.h", "cuda_emu.cpp"
# Name: the file, a text in it and its replacement. These have no defined end where no lane runs.
UNSAFE = {
    "MXFP4 grouped reads C first": ("mxf4_emu.h", "  running_lane();\n  uint32_t in[12];\n  memcpy(in, c, 16);\n",
                                "  uint32_t in[12];\n  memcpy(in, c, 16);\n  running_lane();\n"),
    "no check": (WARP_OP, GUARD, ""),
    "the check does not look for a lane": (WARP_OP, GUARD, GUARD.replace("!B.cur || ", "")),
    "the check does not look at the lane's state": (WARP_OP, GUARD, GUARD.replace(" || B.cur->state != RUN", "")),
    "the check comes behind the copy": (WARP_OP, HEAD + GUARD + "  Fiber* f = B.cur;\n" + COPY, HEAD + "  Fiber* f = B.cur;\n" + COPY + GUARD),
    "a shuffle that looks at the lane itself": (WARP_OP, "  memcpy(in, &v, sizeof v);\n  in[1] = o;\n", "  memcpy(in, &v, sizeof v);\n  B.cur->lane.in[1] = o;\n  in[1] = o;\n"),
    "a ballot that looks at the lane itself": (BUILTINS, "  const uint32_t in = p != 0;\n", "  const uint32_t in = p != 0;\n  emu::B.cur->lane.in[1] = mask;\n"),
    "a matrix product that reads an operand first": (WARP_OP, "  running_lane();\n  uint32_t in[10];\n  memcpy(in, c, 16);\n",
                                                     "  uint32_t in[10];\n  memcpy(in, c, 16);\n  running_lane();\n"),
}
# And how many cases are wrong then, in both builds.
SAFE = {
    "the check refuses all": (WARP_OP, GUARD, GUARD.replace("!B.cur || B.cur->state != RUN", "fn"), 55),
    "another message": (WARP_OP, GUARD, GUARD.replace("a running lane", "a lane"), 20),
    "the ballots are two instructions": (BUILTINS, "  const uint32_t in = p != 0;\n  return emu::warp_op(emu::ballot_warp,",
                                         "  const uint32_t in = p != 0;\n  return emu::warp_op([](emu::Lane* const l[32]) { emu::ballot_warp(l); },", 12),
    "the scheduler does not compare the instructions": (
        SCHEDULER, '    if (f[i]->fn != f[0]->fn) stop("the lanes of a warp are at different instructions");\n', "", 28),
}


def copy(folder, fault):
    root = folder / "tree"
    shutil.rmtree(root, ignore_errors=True)
    shutil.copytree(ROOT / "emu", root / "emu")
    if fault:
        name, old, new = fault
        text = (root / "emu" / name).read_text()
        if text.count(old) != 1 or old == new:
            raise SystemExit(f"{name} has not one place for the fault: {old}")
        (root / "emu" / name).write_text(text.replace(old, new))
    return root


def texts(folder):
    for name, fault, wrong in [("as it is", None, 0)] + [(n, f, 1) for n, f in UNSAFE.items()]:
        r = subprocess.run([sys.executable, "-IB", HERE / "source.py", copy(folder, fault)], capture_output=True, text=True, timeout=60)
        last = f"26 functions, {wrong} without the check at the start"
        if (r.returncode, r.stdout.splitlines()[-1:], r.stderr) != (wrong, [last], ""):
            raise SystemExit(f"{name}: {r}")
        print("ok, read only:", name + ":", last, flush=True)


def runs(folder):
    program = folder / "vote_lane"
    for name, fault in {"as it is": None, **SAFE}.items():
        core = copy(folder, fault and fault[:3]) / "emu"
        wrong = fault[3] if fault else 0
        for build, extra in (("plain", []), ("race check", CHECKED)):
            objects = []
            for source in [core / "api.cpp", core / "cuda_emu.cpp"] + ([core / "shared_races.cpp"] if extra else []) + [HERE / "check.cpp", HERE / "default.cpp"]:
                objects.append(folder / (source.stem + ".o"))
                more = extra if source.parent == HERE else ["-fno-sanitize=thread"]
                subprocess.run(["g++", *FLAGS, *more, f"-I{core}", f"-I{core / 'include'}", "-c", source, "-o", objects[-1]], check=True, timeout=300)
            subprocess.run(["g++", *objects, "-pthread", "-o", program], check=True, timeout=300)
            r = subprocess.run([program], capture_output=True, text=True, timeout=300)
            if (r.returncode, r.stdout) != (int(wrong != 0), f"{CASES} cases, {wrong} not as declared\n"):
                raise SystemExit(f"{name}, {build}: want {wrong} wrong\n{r.returncode} {r.stdout}{r.stderr}")
            print("ok", name + ",", build + ":", r.stdout.strip(), flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        texts(Path(temp))
        runs(Path(temp))
