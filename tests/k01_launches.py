#!/usr/bin/env python3
"""Run Sparkplug's K01 (embedding lookup) on the CPU emulator with the row counts of a prompt of 150 tokens.

  k01_launches.py SPARKPLUG_ROOT [--falsify]

parity::chunked_prefill_meets_its_tolerance reads 149 tokens in passes of 64, 64 and 21 rows and takes the
last one from the control block (`ids` is NULL) in its first decode step. That was read from the engine's
source; no run of the test has recorded it. Those four launches are here, each compared on its own, as that
test does. Not here: the drafter's K01 launches, the later decode steps, the
other kernels, the engine and the device. So this case does not stand for the whole test. The token IDs and
the table are made up; d_model 64 and the vocabulary of 512 are the test's.

Two runs, which differ in what memory holds before a launch, are compared with rows gathered here from the
definition, whose digests are literals below. --falsify also builds broken copies of the kernel and checks
where each one shows.
"""
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

from frozen_byte_compare import MATCH, MISMATCH, compare

ROOT = Path(__file__).resolve().parent.parent
KERNEL = "crates/sparkplug-cuda/kernels/k01_embed.cu"
# The kernel, and the files the row counts and arguments above were read from: when one changes, read it again.
SOURCES = {
    KERNEL: "822fd83d77c1e3ce8b56633ef826a4ab27644c40bc6a6f130f7494d8e94e65b1",
    "crates/sparkplug-cuda/include/sparkplug_cuda.h": "ac6ec91d2b887ee69f797f466069d254bc1da47886f20b90f378dffd802b575e",
    "crates/sparkplug-cuda/src/shadow.rs": "d7fb96dc4328e3f68e67dba32ae2c1d8737546945cf712cb71123d08328893a0",
    "crates/sparkplug-cuda/tests/common/mod.rs": "efbdaa84010b98d8d836fd369035553bb6bd4c9b2e3d7ad6717ed2c5662c1938",
    "crates/sparkplug-cuda/tests/parity.rs": "8c8b5ae485232bb62b4da252d2d952837a7d423a1cbb86c498fbc777614a874c",
    "crates/sparkplug-core/src/engine/admit.rs": "1cc1204c2d3c2d91fa213ee434e55ab01324dba9c0d6eef42411144c7b7a9803",
    "crates/sparkplug-core/src/engine/prefill.rs": "f58ac52e7947fac2f7a87fd460d0baf58b7429263fb1ec6fa6653be4e222fe28",
    "crates/sparkplug-core/src/engine/step.rs": "80832cf231c722300bb27acd05e150c2a434d30dfea01fff37ce91053b90238e",
    "crates/sparkplug-core/src/engine/window.rs": "27826077e2984ca8dc87fee87812e3da136490d508793d43565a5d5c95e99024",
    "crates/sparkplug-format/src/fixture.rs": "9c1298cdaefb3c5fa326524f50465baff280671312709b25c3398e5105150637",
    "crates/sparkplug-models/src/hybrid.rs": "1091e8bec35040fe42e9f75b9583c9b92ef45f6e472585e637982845b1bd8e18",
}
D, VOCAB, PROMPT = 64, 512, 150
ROW = 3 * 2 * D  # bytes of a row in `streams`: three copies of its BF16 embedding
LAUNCHES = {"prefill 1": 64, "prefill 2": 64, "prefill 3": 21, "first decode": 1}
GUARD, FILLS = 512, (0xEE, 0x11)  # harness: bytes around `streams`, and what all of it holds before a launch
SIZE = 2 * GUARD + max(LAUNCHES.values()) * ROW
FROZEN = {
    "inputs": "1586cf51ccf2dbc64ba69b70cb922289f8e3adf49fc1b26bc6d853514391a951",
    "prefill 1": "cfc0a93bc9cd1f2bb3df3aa132ef5de52f31c59c87b0d8ecf4fe246f73521604",
    "prefill 2": "198442e3ae628623cd70f03235fc48e90a024c081cd88c282d2ca21c0dd0010e",
    "prefill 3": "80a33f0b707215a087ddd2a099b2d219560c0e31cf29b9e7fa37447b9cc41713",
    "first decode": "a7b22e8323e81f3f6b3fe5a5ce82d193ff133ed7eb26e910bacd740b289ded5e",
}


def table():
    """BF16 [VOCAB, D]; all 32,768 cells differ, so a cell from the wrong place shows."""
    return b"".join(((40503 * i + 4660) % 65536).to_bytes(2, "little") for i in range(VOCAB * D))


def token_ids():
    ids = [(37 * i + 11) % VOCAB for i in range(PROMPT)]
    ids[40], ids[100], ids[148] = VOCAB - 1, ids[3], 0  # both ends of the vocabulary and a repeat
    return ids


def control_block():
    """SpkStepCtl as `prefilled` in admit.rs leaves it for the first decode step: position (8), rows (16),
    window_ids[0] (24) and context_len (176). Behind it, in place of a second block, IDs that do not exist."""
    block = bytearray(512)
    for at, size, value in ((8, 8, PROMPT - 1), (16, 4, 1), (24, 4, token_ids()[-1]), (176, 8, PROMPT - 1)):
        block[at:at + size] = value.to_bytes(size, "little")
    return bytes(block) + b"\xff" * 512


def expected():
    """The definition: row r of a launch is the table row of its token, three times."""
    cells, ids, at, out = table(), token_ids(), 0, {}
    out["inputs"] = cells + b"".join(i.to_bytes(4, "little") for i in ids) + control_block()
    for name, n in LAUNCHES.items():
        out[name] = b"".join(cells[2 * D * i:2 * D * (i + 1)] * 3 for i in ids[at:at + n])
        at += n
    return out


# The build flags of CMakeLists.txt, which the emulator needs.
FLAGS = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off"]

# Each fault: the text in the kernel, its replacement, then for each launch the first BF16 cell that must be wrong,
# counted from the start of `streams` (None: the launch is right). A cell behind the rows is one too many.
W = 3 * D  # cells of a row
FAULTS = {
    "third copy of a row lost": ("*(uint4*)(s + 2u * d) = v;", "", [2 * D] * 4),
    "last eight cells lost": ("if (first >= d) return;", "if (first + 8u >= d) return;", [D - 8] * 4),
    "groups of eight cells swapped": ("*(const uint4*)(src + first)", "*(const uint4*)(src + (first ^ 8u))", [0] * 4),
    "next token's row": ("r * p.stride) + r * p.step;", "r * p.stride) + r * p.step + 1u;", [0, 0, 0, None]),
    "last id refused": ("id < p.vocab;", "id < p.vocab - 1u;", [40 * W, None, None, None]),
    "rows wrap after 16": ("r = blockIdx.y,", "r = blockIdx.y % 16u,", [16 * W, 16 * W, 16 * W, None]),
    "last row of a launch lost": ("  const bool ok =", "  if (r + 1u == gridDim.y) return;\n  const bool ok =", [63 * W, 63 * W, 20 * W, 0]),
    "one row too many": ("2048u, a->rows);", "2048u, a->rows + 1u);", [64 * W, 64 * W, 21 * W, W]),
    "control block read in a prefill": ("if (p.ids) {", "if (!p.ctl) {", [0, 0, 0, None]),
    "next place of the window": ("window_ids[r - e * p.entry_rows]", "window_ids[r - e * p.entry_rows + 1u]", [None, None, None, 0]),
    "next control block": ("(uint64_t)e * sizeof", "(uint64_t)(e + 1u) * sizeof", [None, None, None, 0]),
}


def broken(kernel, old, new):
    if kernel.count(old) != 1:
        sys.exit(f"INVALID_CASE: '{old}' is in the kernel {kernel.count(old)} times")
    return kernel.replace(old, new)


def build(folder, name, source, sparkplug, core):
    cuda = sparkplug / "crates/sparkplug-cuda"
    program = folder / name
    includes = [ROOT / "adapters/sparkplug", ROOT / "emu", ROOT / "emu/include", *(cuda / x for x in ("kernels", "shim", "include"))]
    subprocess.run(["g++", *FLAGS, *(f"-I{x}" for x in includes), f'-DK01_SOURCE="{source}"', ROOT / "tests/k01_launches.cpp",
                    ROOT / "adapters/sparkplug/runtime.cpp", core, "-o", program], check=True)
    return program


def capture(program, folder, fill):
    """`streams` and its guards after each launch, one after the other."""
    out = folder / "captured"
    out.unlink(missing_ok=True)
    subprocess.run([program, folder / "inputs", out, *map(str, (D, VOCAB, PROMPT, GUARD, fill, *LAUNCHES.values()))], check=True)
    return out.read_bytes()


def judge(want, runs):
    """(status, report, the first wrong cell of each launch in each run) for one capture per fill"""
    status, report, wrong = MATCH, [], [[], []]
    if any(len(data) != len(LAUNCHES) * SIZE for data in runs):
        return MISMATCH, ["a capture has the wrong size"], wrong
    for i, (name, n) in enumerate(LAUNCHES.items()):
        parts = [data[i * SIZE:(i + 1) * SIZE] for data in runs]
        found, lines = compare(want[name], FROZEN[name], *(p[GUARD:GUARD + n * ROW] for p in parts))
        status = max(status, found)
        report += [f"{name}: {line}" for line in lines]
        for run, (part, fill) in enumerate(zip(parts, FILLS)):
            whole = bytes([fill]) * GUARD + want[name] + bytes([fill]) * (SIZE - GUARD - n * ROW)
            cell = next((c // 2 for c in range(SIZE) if part[c] != whole[c]), None)
            wrong[run].append(cell if cell is None else cell - GUARD // 2)
            if part[:GUARD] != whole[:GUARD] or part[GUARD + n * ROW:] != whole[GUARD + n * ROW:]:
                status = max(status, MISMATCH)
                report.append(f"{name}: run {'AB'[run]} writes outside its {n} rows")
    return status, report, wrong


def main():
    if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ["--falsify"]):
        sys.exit(__doc__)
    sparkplug = Path(sys.argv[1]).resolve()
    want = expected()
    for name, data in want.items():
        if hashlib.sha256(data).hexdigest() != FROZEN[name]:
            sys.exit(f"INVALID_CASE: {name} does not have its frozen digest")
    for name, digest in SOURCES.items():
        if hashlib.sha256((sparkplug / name).read_bytes()).hexdigest() != digest:
            sys.exit(f"INVALID_CASE: {name} is not the pinned one")
    subprocess.run(["sha256sum", "--strict", "--quiet", "-c", ROOT / "adapters/sparkplug/source.sha256"], cwd=sparkplug, check=True)

    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        (folder / "inputs").write_bytes(want["inputs"])
        core = folder / "core.o"
        subprocess.run(["g++", *FLAGS, f"-I{ROOT / 'emu'}", f"-I{ROOT / 'emu/include'}", "-c", ROOT / "emu/cuda_emu.cpp", "-o", core], check=True)

        def run(name, source):
            program = build(folder, name, source, sparkplug, core)
            return judge(want, [capture(program, folder, fill) for fill in FILLS])

        status, report, _ = run("k01", sparkplug / KERNEL)
        print("K01, launches of 64, 64, 21 and 1 rows: " + ("MATCH" if status == MATCH else "MISMATCH") + " (output bytes; dispatch NOT_OBSERVED)")
        print("  " + "\n  ".join(report))
        if status != MATCH or len(sys.argv) == 2:
            return status

        missed = 0
        for i, (name, (old, new, cells)) in enumerate(FAULTS.items()):
            source = folder / f"fault{i}.cu"
            source.write_text(broken((sparkplug / KERNEL).read_text(), old, new))
            status, report, wrong = run(f"fault{i}", source)
            right = status == MISMATCH and wrong == [cells, cells]
            missed += not right
            print(f"{'caught' if right else 'FALSIFIER_MISSED'}: {name}; first wrong cells {wrong[0]} and {wrong[1]}")
            print("  " + "\n  ".join(report))
        print(f"{len(FAULTS) - missed} of {len(FAULTS)} faults caught at the predicted place")
        return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
