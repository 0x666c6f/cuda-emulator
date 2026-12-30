# SPDX-License-Identifier: Apache-2.0
"""Check the spellings, then check.cpp with the race check: with the header as it is, and with one fault in it each.

    python3 -IB tests/warp_votes/verify.py

There is no copy without the check of the running lane: a vote where none runs has no defined end then."""

from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "emu"
FLAGS = ["-std=c++17", "-O2", "-ffp-contract=off", "-fno-strict-aliasing", "-fno-extern-tls-init", "-U_FORTIFY_SOURCE",
         "-fno-lto", "-fno-ipa-icf"]
PATHS = [f"-I{CORE}", f"-I{CORE / 'include'}"]
# What cuda_emulator::races gives the files of a program.
CHECKED = ["-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset", "-DCUDA_EMU_SHARED_RACES"]
CASES = 51
VOTE = "  const uint32_t in = predicate != 0;\n"
# Name: the texts with their replacements, how many cases are wrong then, and what the first of them says of the answers.
FAULTS = {
    "ANY is ALL": ({"ALL ? yes == lanes : yes != 0u;": "yes == lanes;"}, 5, "5184 words, 1280 unlike, first in block 0 round 0 thread 32, any: 0, not 1"),
    "ALL is ANY": ({"ALL ? yes == lanes : yes != 0u;": "yes != 0u;"}, 5, "5184 words, 1152 unlike, first in block 0 round 0 thread 32, all: 1, not 0"),
    "raw predicates are added": ({VOTE: "  const uint32_t in = uint32_t(predicate);\n"}, 5, "5184 words, 192 unlike, first in block 0 round 1 thread 0, all: 0, not 1"),
    "only positive numbers vote": ({VOTE: "  const uint32_t in = predicate > 0;\n"}, 5, "5184 words, 480 unlike, first in block 0 round 0 thread 32, any: 0, not 1"),
    "lane 31 has no vote": ({"lanes++, yes += l[i]->in[0];": "lanes++, yes += i < 31 ? l[i]->in[0] : 0u;"}, 8, "5184 words, 384 unlike, first in block 0 round 0 thread 32, any: 0, not 1"),
    "one exchange function for both": ({
        VOTE: "  const uint32_t in[2] = {predicate != 0, ALL};\n", "warp_op(vote_warp<ALL>, &in, 1)": "warp_op(vote_warp<false>, in, 2)",
        "if (l[i]) l[i]->out[0] = answer;\n}\ntemplate void vote_warp<false>": "if (l[i]) l[i]->out[0] = l[i]->in[1] ? yes == lanes : yes != 0u;\n}\ntemplate void vote_warp<false>"}, 4, ""),
    "a part of the mask is the whole": ({"if (mask != 0xFFFFFFFFu) return int(vote_part<ALL": "if (false) return int(vote_part<ALL"}, 8, ""),
    "a vote is a fence": ({VOTE: "  static char here;\n  warp_barrier(&here, mask);\n" + VOTE}, 26, ""),
}


def spellings():
    for op, rest in (("ANY", "ALL"), ("ALL", "ANY")):
        call = f"__{op.lower()}_sync"
        use = f"int f(int x) {{ return {call}(0xFFFFFFFFu, x); }}\n"
        for label, enabled, code in (("disabled", "", use), ("disabled beside the other", rest, use),
                                     ("a function of the caller", rest, f"int {call}(unsigned, int x) {{ return x; }}\n"), ("enabled", op, use)):
            source = (f"#define CUDA_EMU_ENABLE_{enabled}_SYNC\n" if enabled else "") + '#include "cuda_builtins.h"\n' + code
            r = subprocess.run(["g++", *FLAGS, *PATHS, "-Wall", "-Wextra", "-fsyntax-only", "-x", "c++", "-"], input=source,
                               capture_output=True, text=True, timeout=120)
            refused = r.returncode == 1 and any("error:" in l and call in l for l in r.stderr.splitlines())
            if not refused if label.startswith("disabled") else r.returncode or r.stderr:
                raise SystemExit(f"{call}, {label}: {r}")
            print("ok", call, label, flush=True)


def values(folder):
    good = {file: (CORE / file).read_text() for file in ("cuda_builtins.h", "cuda_emu.cpp")}
    for name, (changes, _, _) in FAULTS.items():
        for old in changes:
            if sum(text.count(old) for text in good.values()) != 1:
                raise SystemExit(f"cuda_builtins.h and cuda_emu.cpp have not one place for the fault: {name}")
    objects = []
    for name in ("api", "cuda_emu", "shared_races"):
        objects.append(folder / f"{name}.o")
        subprocess.run(["g++", *FLAGS, *PATHS, "-fno-sanitize=thread", "-c", CORE / f"{name}.cpp", "-o", objects[-1]], check=True, timeout=300)
    check, program = folder / "check.o", folder / "warp_votes"
    for name, (changes, wrong, first) in {"the header as it is": ({}, 0, ""), **FAULTS}.items():
        for file, text in good.items():
            for old, new in changes.items():
                text = text.replace(old, new)
            (folder / file).write_text(text)
        subprocess.run(["g++", *FLAGS, *PATHS, "-fno-sanitize=thread", "-c", folder / "cuda_emu.cpp", "-o", folder / "cuda_emu.o"], check=True, timeout=300)
        subprocess.run(["g++", f"-I{folder}", *FLAGS, *CHECKED, *PATHS, "-c", Path(__file__).with_name("check.cpp"), "-o", check], check=True, timeout=300)
        subprocess.run(["g++", check, *objects, "-o", program], check=True, timeout=300)
        r = subprocess.run([program], capture_output=True, text=True, timeout=300)
        if (r.returncode, r.stdout) != (int(wrong != 0), f"{CASES} cases, {wrong} not as declared\n") or r.stderr.count(first) < 5 * bool(first):
            raise SystemExit(f"{name}: want {wrong} wrong, {first}\n{r.returncode} {r.stdout}{r.stderr}")
        print("ok", name + ":", r.stdout.strip(), first, flush=True)


if __name__ == "__main__":
    spellings()
    with tempfile.TemporaryDirectory() as temp:
        values(Path(temp))
