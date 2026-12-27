#!/usr/bin/env python3
"""Run a deterministic CPU-emulator schedule matrix and compare full raw output bytes.

Example: check_schedules.py --report evidence.json -- ./fixture control '{output}'
The fixture must reset inputs on every invocation and write ALL compared bytes to the supplied path.
This is a functional diagnostic for exercised paths, not a proof of GPU race freedom.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

BLOCKS = ("ascending", "descending", "seeded:17")
WARPS = ("ascending", "descending", "seeded:17", "interleaved:17", "interleaved:73")


def first_difference(a, b):
    if a == b:
        return None
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


def verify(command, timeout):
    results = []
    reference = None
    failed = False
    with tempfile.TemporaryDirectory(prefix="emu-schedules-") as temp:
        for b in BLOCKS:
            for w in WARPS:
                output = Path(temp) / f"output-{len(results)}.bin"
                env = dict(os.environ, SPARKPLUG_EMU_BLOCK_ORDER=b, SPARKPLUG_EMU_WARP_ORDER=w)
                argv = [arg.replace("{output}", str(output)) for arg in command]
                row = {"block_order": b, "warp_order": w}
                try:
                    p = subprocess.run(argv, env=env, capture_output=True, timeout=timeout, check=False)
                    row["exit_code"] = p.returncode
                    if p.returncode:
                        row["error"] = "fixture failed"
                        row["stderr"] = p.stderr.decode("utf-8", "replace")[-4000:]
                    elif not output.is_file() or output.is_symlink() or output.stat().st_size == 0:
                        row["error"] = "missing or empty output"
                    else:
                        raw = output.read_bytes()
                        row.update(size=len(raw), sha256=hashlib.sha256(raw).hexdigest())
                        if reference is None:
                            reference = raw
                        mismatch = first_difference(reference, raw)
                        if mismatch is not None:
                            row.update(error="output mismatch", first_difference=mismatch)
                except subprocess.TimeoutExpired:
                    row["error"] = "timeout"
                except OSError as exc:
                    row.update(error="fixture or output unavailable", detail=str(exc))
                row["verdict"] = "FAIL" if "error" in row else "PASS"
                failed |= "error" in row
                results.append(row)
    return {"verdict": "FAIL" if failed else "PASS", "command": command, "runs": results,
            "scope": "CPU functional output bytes; fresh fixture process per schedule; no hardware claim"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timeout", type=float, default=30)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command and a.command[0] == "--" else a.command
    if not command or not any("{output}" in arg for arg in command) or not 0 < a.timeout <= 3600:
        p.error("require a fixture command with {output} and a positive bounded timeout")
    result = verify(command, a.timeout)
    a.report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(f"{result['verdict']}: {sum(r['verdict'] == 'PASS' for r in result['runs'])}/{len(result['runs'])} schedules match and execute")
    return int(result["verdict"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
