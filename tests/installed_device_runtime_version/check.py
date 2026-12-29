# SPDX-License-Identifier: Apache-2.0
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

fixtures = Path(__file__).with_name("fixtures")
digests = {
    "device": "bd12976eefaf2f1affcca686ead045ca03622f9691972b6ad5804cb4a1e8a9ad",
    "host": "bf4e764ce564a75af8fb0a0c59e20b7ea3902db7aa6c36ea3b8c39edacf38ebb",
}
initial_values = (-1, -2)


def require(condition, reason):
    if not condition:
        raise SystemExit(reason)


def parse(trace):
    lines = [line.split("\t") for line in trace.decode("ascii").splitlines()]
    require(len(lines) == len(initial_values) + 1 and lines[0] == ["initial", "status", "value"]
            and all(len(row) == 3 for row in lines[1:]), "Unexpected trace format")
    rows = [tuple(map(int, row)) for row in lines[1:]]
    require(tuple(row[0] for row in rows) == initial_values, "Unexpected initial output enums")
    return {initial: (status, value) for initial, status, value in rows}


def differences(expected, observed):
    left, right = parse(expected), parse(observed)
    return {(initial, field) for initial in initial_values
            for index, field in enumerate(("status", "value"))
            if left[initial][index] != right[initial][index]}


def replay(binary, *args):
    with tempfile.TemporaryDirectory() as work:
        host = Path(work) / "host.tsv"
        process = subprocess.run([binary, str(host), *args], capture_output=True, timeout=5)
        require(process.returncode == 0 and not process.stderr, f"CPU replay failed: {process.stderr!r}")
        return {"device": process.stdout, "host": host.read_bytes()}


for mode, binary in zip(("legacy", "per-thread"), sys.argv[1:], strict=True):
    normal = replay(binary)
    faults = {
        "unchanged device output": (replay(binary, "--leave-device-output"), initial_values),
        "host version in device output": (replay(binary, "--use-host-version"), (13050, 13050)),
    }
    for surface in ("device", "host"):
        for repeat in (1, 2, 3):
            label = f"{mode}-{surface}-{repeat}"
            reference = (fixtures / f"{label}.tsv").read_bytes()
            require(sha256(reference).hexdigest() == digests[surface], f"{label}: job 626 capture changed")
            fields = differences(reference, normal[surface])
            require(not fields, f"{label}: mismatched fields {sorted(fields)}")
            require(reference == normal[surface], f"{label}: trace bytes differ")
            for fault, (wrong, values) in faults.items():
                if surface == "device":
                    expected_fields = {(initial, "value") for initial in initial_values}
                    require(differences(reference, wrong[surface]) == expected_fields,
                            f"{label}: {fault} must affect both outputs and neither status")
                    require(tuple(value for _, value in parse(wrong[surface]).values()) == values,
                            f"{label}: {fault} emitted unexpected values")
                else:
                    require(reference == wrong[surface], f"{label}: {fault} changed the host trace")
        for initial, (status, value) in parse(normal[surface]).items():
            print(f"{mode} {surface} initial={initial}: status={status} value={value}")

    for fault in faults:
        print(f"{mode}: {fault} caught for both initial values, with statuses and host controls intact.")
