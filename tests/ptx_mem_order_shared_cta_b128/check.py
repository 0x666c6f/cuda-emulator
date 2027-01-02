# SPDX-License-Identifier: Apache-2.0
"""Compare the relocated emulator package to retained raw GB10 job 3561 records."""
import hashlib
import os
from pathlib import Path
import re
import resource
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
TRANSLATOR = HERE.parents[1] / "tools" / "inline_ptx.py"
RECORD = struct.Struct("<10Q6I")
CAPTURE = "400a3ef8767a326389791dbbe1a4b509353160d5aa7645edd6b5d8e9ba1df978"
ORDERS = ("ascending", "descending", "seeded:17")
STORE_OPERAND = re.compile(r'("st\.release\.cta\.shared::cta\.b128", [^,]+, )(cuda_emu_ptx_\d+)(\))')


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
        rows[row] = RECORD.pack(*(int(v, 16 if i < 10 else 10)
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
    with tempfile.TemporaryDirectory(prefix="ordered-shared-b128-installed-") as directory:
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
        assert text.count('::emu::ptx::generic::acquire_shared_b128("ld.acquire.cta.shared::cta.b128"') == 1
        match, = STORE_OPERAND.finditer(text)
        register = match[2]
        truncation = f"::emu::ptx::Register128(uint64_t({register}))"

        def build_run(name, source):
            source_file, executable = work / f"{name}.ii", work / name
            source_file.write_text(source)
            subprocess.run([*flags, "-O0" if config == "Debug" else "-O3",
                            source_file, library, "-o", executable], check=True, timeout=60)
            return executable

        replay = build_run("normal", text)
        faulty = text[:match.start(2)] + truncation + text[match.end(2):]
        truncated = build_run("truncated", faulty)
        assert gold[2] == gold[3] and gold[2] != gold[4]
        for order in ORDERS:
            assert passed(run(replay, order)) == dict(enumerate(gold[:4])), order
            assert passed(run(truncated, order, "2")) == {2: gold[4]}, order
        print("GB10 3561: aligned shared CTA acquire, release and two-warp handoff, "
              "generic CTA and high-half truncation control in three warp orders")


if __name__ == "__main__":
    main()
