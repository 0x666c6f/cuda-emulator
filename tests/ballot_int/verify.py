# SPDX-License-Identifier: Apache-2.0
"""What compiles with the switch and without it, then check.cpp with the header as it is and with one fault in it each.

    python3 -IB tests/ballot_int/verify.py"""

from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
CORE, HERE = ROOT / "emu", Path(__file__).resolve().parent
FLAGS = ["-std=c++17", "-O2", "-ffp-contract=off", "-fno-strict-aliasing", "-fno-extern-tls-init", "-U_FORTIFY_SOURCE",
         "-fno-lto", "-fno-ipa-icf"]
PATHS = [f"-I{CORE}", f"-I{CORE / 'include'}"]
SWITCH, INCLUDE = "#define CUDA_EMU_ENABLE_BALLOT_INT\n", '#include "cuda_builtins.h"\n'
HAS = ("#include <type_traits>\n"
       "static_assert(std::is_same<decltype(&__ballot_sync), uint32_t (*)(uint32_t, %s)>::value, \"type\");\n")
POINTER = "uint32_t f(const int* p) { return __ballot_sync(0xFFFFFFFFu, p); }\n"
API = (ROOT / "tests/api.cpp").read_text()
# What, the source, and what the compiler says if it must refuse it.
SPELLINGS = (
    ("the default takes a bool", INCLUDE + HAS % "bool", ""),
    ("with the switch an int", SWITCH + INCLUDE + HAS % "int", ""),
    ("a second include", SWITCH + INCLUDE + INCLUDE + HAS % "int", ""),
    ("the switch behind the first of two includes", INCLUDE + SWITCH + INCLUDE,
     "define CUDA_EMU_ENABLE_BALLOT_INT before the first include of cuda_builtins.h"),
    ("the switch behind the last include does nothing", INCLUDE + SWITCH + HAS % "bool", ""),
    ("a pointer to the default", INCLUDE + POINTER, ""),
    ("a pointer to an int, as in CUDA", SWITCH + INCLUDE + POINTER, "invalid conversion from"),
    ("the list of API 1", API, ""),
    ("the list of API 1 with the switch", SWITCH + API, "static assertion failed: __ballot_sync"),
)
CASES = 25
INT, BOOL = "uint32_t __ballot_sync(uint32_t mask, int p)", "uint32_t __ballot_sync(uint32_t mask, bool p)"
VOTE = "const uint32_t in = p != 0;"
# Name: the function, a text in it and its replacement, how many cases are wrong then, and what the five runs of the values say.
FAULTS = {
    "a bool with the switch": (INT, INT, INT.replace("int p", "bool p"), 7,
                               "5760 words, 672 unlike, first in block 0 round 0 thread 32, int: 2147483648, not 0"),
    "only positive numbers vote": (INT, VOTE, "const uint32_t in = p > 0;", 6,
                                   "5760 words, 512 unlike, first in block 0 round 8 thread 32, int: 0, not 2147483648"),
    "only the low byte votes": (INT, VOTE, "const uint32_t in = uint8_t(p);", 5,
                                "5760 words, 512 unlike, first in block 0 round 11 thread 0, int: 0, not 2147483648"),
    "an int without the switch": (BOOL, BOOL, BOOL.replace("bool p", "int p"), 6,
                                  "5760 words, 672 unlike, first in block 0 round 0 thread 32, bool: 0, not 2147483648"),
    "a part of the mask is the whole": (INT, "if (mask != 0xFFFFFFFFu)", "if (false)", 5, ""),
    "an exchange of its own": (INT, "emu::ballot_warp, &in", "[](emu::Lane* const l[32]) { emu::ballot_warp(l); }, &in", 3, ""),
}


def spellings():
    for label, source, says in SPELLINGS:
        r = subprocess.run(["g++", *FLAGS, *PATHS, "-Wall", "-Wextra", "-fsyntax-only", "-x", "c++", "-"], input=source,
                           capture_output=True, text=True, timeout=120)
        if (r.returncode != 1 or says not in r.stderr) if says else r.returncode:
            raise SystemExit(f"{label}: {r.returncode}\n{r.stderr}")
        print("ok", label, flush=True)


def values(folder):
    good = (CORE / "cuda_builtins.h").read_text()
    objects = []
    for name in ("api", "cuda_emu"):
        objects.append(folder / f"{name}.o")
        subprocess.run(["g++", *FLAGS, *PATHS, "-c", CORE / f"{name}.cpp", "-o", objects[-1]], check=True, timeout=300)
    # The sources are copied, so that ballot.h finds the header of this folder.
    for name in ("ballot.h", "check.cpp", "default.cpp"):
        (folder / name).write_text((HERE / name).read_text())
    program = folder / "ballot_int"
    for name, fault in {"the header as it is": None, **FAULTS}.items():
        text, wrong, says = good, 0, ""
        if fault:
            function, old, new, wrong, says = fault
            if good.count(function) != 1:
                raise SystemExit(f"cuda_builtins.h has not one {function}")
            at = good.index(function)
            end = good.index("\n}\n", at)
            if good.count(old, at, end) != 1:
                raise SystemExit(f"cuda_builtins.h has no place for the fault: {name}")
            text = good[:at] + good[at:end].replace(old, new) + good[end:]
        (folder / "cuda_builtins.h").write_text(text)
        subprocess.run(["g++", f"-I{folder}", *FLAGS, *PATHS, *(["-DBALLOT_FAULT"] if fault else []), folder / "check.cpp", folder / "default.cpp",
                        *objects, "-o", program], check=True, timeout=300)
        r = subprocess.run([program], capture_output=True, text=True, timeout=300)
        # Odd lanes also vote with -1 in the separate function-call case.
        if name == "only positive numbers vote":
            odd = "320 words, 64 unlike, first in block 0 round 0 thread 0, odd lanes: 0, not 2863311530"
            if r.stderr.count(odd) != 1:
                raise SystemExit(f"{name}: missing the odd-lane failure\n{r.stderr}")
        if (r.returncode, r.stdout) != (int(wrong != 0), f"{CASES} cases, {wrong} not as declared\n") or (says and r.stderr.count(says) != 5):
            raise SystemExit(f"{name}: want {wrong} wrong, {says}\n{r.returncode} {r.stdout}{r.stderr}")
        print("ok", name + ":", r.stdout.strip(), says, flush=True)


if __name__ == "__main__":
    spellings()
    with tempfile.TemporaryDirectory() as temp:
        values(Path(temp))
