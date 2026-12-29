# SPDX-License-Identifier: Apache-2.0
"""Build races.cpp with the race check, then with one fault in the core each. Every copy must have exactly the cases wrong that it is meant to.

    python3 -IB tests/block_votes/races.py"""

from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "emu"
FLAGS = ["-std=c++17", "-O2", "-ffp-contract=off", "-fno-strict-aliasing", "-fno-extern-tls-init",
         "-U_FORTIFY_SOURCE", "-fno-lto"]
# What cuda_emulator::races gives the files of a program.
CHECKED = ["-fsanitize=thread", "--param=tsan-distinguish-volatile=1", "-fno-builtin-memcpy", "-fno-builtin-memmove", "-fno-builtin-memset", "-DCUDA_EMU_SHARED_RACES"]
CASES = 151
VOTE = "#define CUDA_EMU_BLOCK_VOTE("
# Name: the file, the text (behind a mark, if there is one), its replacement, and how many cases are wrong then.
FAULTS = {
    "the race check is not told of a block barrier": (
        "cuda_emu.cpp", "", "    B.cur = nullptr;\n    if (races_block) races_block();\n", "    B.cur = nullptr;\n", 87),
    "count and AND wait for the warp alone": (
        "cuda_builtins.h", VOTE, "emu::block_sync(&result);", "emu::warp_barrier(&result, 0xFFFFFFFFu);", 41),
    "a block starts with the order of the one before": (
        "shared_races.cpp", "", "  std::fill(S.block_clock.begin(), S.block_clock.end(), 0);\n", "", 32),
    "a launch starts with the global accesses of the one before": (
        "shared_races.cpp", "", " r.pages.clear();", " (void)r;", 12),
}


def changed(name, mark, old, new):
    text = (CORE / name).read_text()
    head, found, tail = text.partition(mark) if mark else ("", "", text)
    if (mark and not found) or tail.count(old) != 1:
        raise SystemExit(f"{name} has not one place for the fault: {old.strip()}")
    return head + found + tail.replace(old, new)


def judged(folder, name, wrong):
    program = folder / "races"
    objects = []
    for source, options in ((Path(__file__).with_name("races.cpp"), CHECKED), (CORE / "api.cpp", []),
                            (CORE / "cuda_emu.cpp", []), (CORE / "shared_races.cpp", ["-fno-sanitize=thread"])):
        copy = folder / source.name
        objects.append(folder / f"{source.stem}.o")
        subprocess.run(["g++", f"-I{folder}", *FLAGS, *options, f"-I{CORE}", f"-I{CORE / 'include'}", "-c",
                        copy if copy.exists() else source, "-o", objects[-1]], check=True, timeout=300)
    subprocess.run(["g++", *objects, "-o", program], check=True, timeout=300)
    r = subprocess.run([program], capture_output=True, text=True, timeout=300)
    if (r.returncode, r.stdout) != (int(wrong != 0), f"{CASES} cases, {wrong} not as declared\n"):
        raise SystemExit(f"{name}: want {wrong} wrong\n{r.returncode} {r.stdout}{r.stderr}")
    print("ok", name + ":", r.stdout.strip(), flush=True)


if __name__ == "__main__":
    texts = {name: changed(*fault[:4]) for name, fault in FAULTS.items()}
    with tempfile.TemporaryDirectory() as temp:
        (Path(temp) / "good").mkdir()
        judged(Path(temp) / "good", "the core as it is", 0)
        for i, (name, fault) in enumerate(FAULTS.items()):
            folder = Path(temp) / f"fault{i}"
            folder.mkdir()
            (folder / fault[0]).write_text(texts[name])
            judged(folder, name, fault[4])
