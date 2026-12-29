"""Check the frozen GPU capture and its control against the retained CPU suite."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import runpy
import struct
import subprocess
import sys

kit = Path(__file__).resolve().parent
suite = runpy.run_path(str(kit / "exact.py"))
capture, cpu = map(Path, sys.argv[1:])
labels = ("fused scalar x", "fused scalar y", "fused packed x", "fused packed y",
          "split scalar x", "split scalar y", "split packed x", "split packed y")
for name, mantissa, want_count in (("fp16", 10, 1974), ("bf16", 7, 1078)):
    cases = suite["corpus"](mantissa)
    inputs = b"".join(struct.pack("<6H", *case) for case in cases)
    assert inputs == (capture / f"{name}.in").read_bytes()
    hardware = (capture / f"{name}.bin").read_bytes()
    swapped = (capture / f"{name}.swap").read_bytes()
    host = subprocess.run([cpu.resolve(), name], input=inputs, capture_output=True, check=True).stdout
    assert len(host) == len(hardware) == len(swapped) == 16*len(cases)
    changed = Counter()
    diffs = Counter()
    for row, got, control, actual_cpu in zip(
            cases, struct.iter_unpack("<8H", hardware), struct.iter_unpack("<8H", swapped),
            struct.iter_unpack("<8H", host), strict=True):
        f = tuple(suite["expected"](*row[i:i+3], mantissa, False) for i in (0, 3))
        s = tuple(suite["expected"](*row[i:i+3], mantissa, True) for i in (0, 3))
        expected = f + f + s + s
        assert actual_cpu == expected, (name, row, actual_cpu, expected)
        assert control == got[4:] + got[:4], (name, row, control, got)
        for i, (actual, wrong, ref) in enumerate(zip(got, control, expected, strict=True)):
            if actual != ref:
                if not diffs:
                    print(f"{name} first discrepancy {row}: {labels[i]} {actual:04x} != {ref:04x}")
                diffs[labels[i]] += 1
            if wrong != ref:
                changed[labels[i]] += 1
    print(f"{name}: {len(hardware)//2} words, GB10 versus CPU and exact mismatches {dict(diffs)}")
    print(f"{name}: swapped-rounding mismatches {changed.total()}, per output {dict(changed)}")
    print(f"{name}: nominal sha256={sha256(hardware).hexdigest()}, control sha256={sha256(swapped).hexdigest()}")
    assert not diffs
    assert set(changed) == set(labels) and all(changed[label] == want_count for label in labels)
