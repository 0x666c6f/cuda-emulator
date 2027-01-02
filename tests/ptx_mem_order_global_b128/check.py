# SPDX-License-Identifier: Apache-2.0
"""Compare the relocated emulator package to retained raw GB10 job 3438 records."""
import hashlib
import os
from pathlib import Path
import re
import resource
import signal
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
TRANSLATOR = HERE.parents[1] / "tools" / "inline_ptx.py"
RECORD = struct.Struct("<4Q2I4QI")
CAPTURE = "909f5238cb95e577ee753aacbc87d122c751517293acaa812179376dc4e213f9"
ORDERS = ("ascending", "descending", "seeded:17")
STORE_OPERAND = re.compile(r'("st\.release\.gpu\.global\.b128", [^,]+, )(cuda_emu_ptx_\d+)(\))')


def capture():
    raw = (HERE / "gb10.bin").read_bytes()
    assert len(raw) == 15 * RECORD.size and hashlib.sha256(raw).hexdigest() == CAPTURE
    rows = [raw[i:i + RECORD.size] for i in range(0, len(raw), RECORD.size)]
    assert rows[:5] == rows[5:10] == rows[10:]
    return rows[:5]


def decode(stdout):
    rows = {}
    for line in stdout.splitlines():
        mode, *fields = line.split()
        row = int(mode)
        assert row not in rows
        rows[row] = RECORD.pack(*(int(v, 16 if i < 4 or 6 <= i < 10 else 10)
                                  for i, v in enumerate(fields)))
    return rows


def run(executable, order, *args):
    return subprocess.run([executable, *args], env={**os.environ, "CUDA_EMU_WARP_ORDER": order},
                          capture_output=True, text=True, timeout=15)


def passed(result):
    assert result.returncode == 0, (result.returncode, result.stderr)
    return decode(result.stdout)


def main():
    cxx, build, config, include_dir, lib_dir, archive = sys.argv[1:]
    gold = capture()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix="ordered-b128-installed-") as directory:
        work = Path(directory)
        first, moved = work / "first", work / "moved"
        subprocess.run(["cmake", "--install", build, "--config", config, "--prefix", first],
                       check=True, stdout=subprocess.DEVNULL, timeout=60)
        first.rename(moved)
        assert not first.exists()
        include = moved / include_dir / "cuda-emulator"
        library = moved / lib_dir / archive
        flags = [cxx, "-std=c++17", "-w", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init",
                 "-fno-strict-aliasing", "-ffp-contract=off", "-pthread", f"-I{include}", f"-I{include / 'include'}"]
        raw, lowered = work / "raw.ii", work / "replay.ii"
        subprocess.run([*flags, "-DCUDA_EMULATOR_TRANSLATE_PTX", "-x", "c++", "-E", "-P",
                        HERE / "replay.cu", "-o", raw], check=True, timeout=60)
        subprocess.run([sys.executable, "-IB", TRANSLATOR, "--strict", raw, "-o", lowered],
                       check=True, timeout=60)
        text = lowered.read_text()
        assert "Order::acquire, ::emu::ptx::generic::Scope::gpu, ::emu::ptx::Register128, true" in text
        assert "Order::release, ::emu::ptx::generic::Scope::gpu, ::emu::ptx::Register128, true" in text
        match, = STORE_OPERAND.finditer(text)
        register = match[2]
        truncation = f"::emu::ptx::Register128(uint64_t({register}))"
        swapped = f"((({register}) << 64) | (({register}) >> 64))"

        def build_run(name, source):
            source_file, executable = work / f"{name}.ii", work / name
            source_file.write_text(source)
            subprocess.run([*flags, "-O0" if config == "Debug" else "-O3",
                            source_file, library, "-o", executable], check=True, timeout=60)
            return executable

        replay = build_run("normal", text)
        for order in ORDERS:
            assert passed(run(replay, order)) == {0: gold[0], 1: gold[1]}, order
        assert passed(run(replay, ORDERS[0], "shared-generic")) == {4: gold[4]}
        rejected = run(replay, ORDERS[0], "wrong-space-load")
        assert rejected.returncode == -signal.SIGABRT and "ld.global: shared address" in rejected.stderr, rejected
        for name, value, index in (("width", truncation, 2), ("halves", swapped, 3)):
            faulty = text[:match.start(2)] + value + text[match.end(2):]
            mutant = build_run(name, faulty)
            assert gold[index] != gold[0]
            assert passed(run(mutant, ORDERS[0])) == {0: gold[index], 1: gold[1]}, name
        print("GB10 3438: two 16-byte forms, 3 warp orders, handoff and guards, "
              "width and half-swap controls, generic shared and explicit-global load refusal")


if __name__ == "__main__":
    main()
