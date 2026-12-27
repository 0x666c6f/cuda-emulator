#!/usr/bin/env python3
"""CPU schedule matrix, progress/order controls, and refusal cases."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

fixture = sys.argv[1]
tool = Path(__file__).resolve().parents[2] / "tools/check_schedules.py"

with tempfile.TemporaryDirectory() as work:
    work = Path(work)
    def run_matrix(name, mode):
        report = work / (name + ".json")
        p = subprocess.run([sys.executable, str(tool), "--timeout", "10", "--report", str(report), "--", fixture, mode, "{output}"])
        return p.returncode, json.loads(report.read_text())

    rc, result = run_matrix("control", "control")
    assert rc == 0 and result["verdict"] == "PASS" and len(result["runs"]) == 15
    assert len({r["sha256"] for r in result["runs"]}) == 1
    rc, result = run_matrix("mutant", "mutant")
    assert rc == 1 and any(r.get("first_difference") is not None for r in result["runs"])

    def trace(mode, repeat):
        path = work / f"{mode}-{repeat}.bin"
        subprocess.run([fixture, "trace", str(path)], env={**os.environ, "SPARKPLUG_EMU_WARP_ORDER": mode}, check=True, timeout=10)
        return struct.unpack("<64I", path.read_bytes())

    asc, desc = trace("ascending", 0), trace("descending", 0)
    assert asc[:16] == tuple(4*r+w for w in range(4) for r in range(4))
    assert desc[:16] == tuple(4*r+w for w in reversed(range(4)) for r in range(4))
    for seed in (0, 17, 73, 4294967295):
        mode = f"interleaved:{seed}"
        observed = trace(mode, 0)
        assert observed == trace(mode, 1), mode
        assert sorted(observed[:16]) == list(range(16))
        assert set(observed[:4]) == set(range(4)), "first round must reach every warp before resuming the first"
    assert trace("interleaved:17", 0) != trace("interleaved:73", 0)
    for mode in ("invalid", "seeded:", "seeded:4294967296", "interleaved:-1"):
        p = subprocess.run([fixture, "trace", str(work / "invalid.bin")], env={**os.environ, "SPARKPLUG_EMU_WARP_ORDER": mode}, capture_output=True, timeout=10)
        assert p.returncode != 0 and b"invalid warp order" in p.stderr

    # A fixture that exits 0 without producing bytes must never receive PASS.
    report = work / "missing.json"
    p = subprocess.run([sys.executable, str(tool), "--report", str(report), "--", sys.executable, "-c", "pass", "{output}"])
    assert p.returncode == 1 and all(r["error"] == "missing or empty output" for r in json.loads(report.read_text())["runs"])
    # Confirm timeout and malformed length are distinct failures (not a silent pass).
    report = work / "timeout.json"
    p = subprocess.run([sys.executable, str(tool), "--timeout", "0.01", "--report", str(report), "--", sys.executable, "-c", "import time; time.sleep(2)", "{output}"])
    assert p.returncode == 1 and all(r["error"] == "timeout" for r in json.loads(report.read_text())["runs"])
    report = work / "length.json"
    code = "import os,sys,pathlib; pathlib.Path(sys.argv[1]).write_bytes(b'abc' if os.environ['SPARKPLUG_EMU_WARP_ORDER']=='ascending' else b'ab')"
    p = subprocess.run([sys.executable, str(tool), "--report", str(report), "--", sys.executable, "-c", code, "{output}"])
    assert p.returncode == 1 and all(r.get("first_difference") == 2 for r in json.loads(report.read_text())["runs"] if r["warp_order"] != "ascending")
    print("schedule matrix: deterministic positive, order-sensitive mutant, interleaving, malformed-mode and missing-output controls passed")
