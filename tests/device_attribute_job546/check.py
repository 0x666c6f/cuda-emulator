# SPDX-License-Identifier: Apache-2.0
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

fixtures = Path(__file__).with_name("fixtures")
digest = "87ead1de5cc41b1735082395b16f1496d614edcfb268f5041eb922a099fe99da"
attributes = {1: "maximum threads per block", 10: "warp size",
              75: "compute capability major", 76: "compute capability minor"}


def require(condition, reason):
    if not condition:
        raise SystemExit(reason)


def parse(trace):
    lines = [line.split("\t") for line in trace.decode("ascii").splitlines()]
    require(len(lines) == 5 and lines[0] == ["attribute", "device", "status", "value"]
            and all(len(row) == 4 for row in lines[1:]), "Unexpected trace format")
    rows = [tuple(map(int, row)) for row in lines[1:]]
    require([row[0] for row in rows] == list(attributes)
            and all(row[1] == 0 for row in rows), "Unexpected attributes or device ordinal")
    return {attribute: (status, value) for attribute, _, status, value in rows}


def differences(expected, observed):
    left, right = parse(expected), parse(observed)
    return {(attribute, field) for attribute in attributes
            for index, field in enumerate(("status", "value"))
            if left[attribute][index] != right[attribute][index]}


def replay(*args):
    with tempfile.TemporaryDirectory() as work:
        host = Path(work) / "host.tsv"
        process = subprocess.run([sys.argv[1], str(host), *args], capture_output=True, timeout=5)
        require(process.returncode == 0 and not process.stderr, f"CPU replay failed: {process.stderr!r}")
        return {"device": process.stdout, "host": host.read_bytes()}


normal = replay()
wrong = replay("--swap-device-outputs")
for mode in ("legacy", "per-thread"):
    for surface in ("device", "host"):
        for repeat in (1, 2, 3):
            label = f"{mode}-{surface}-{repeat}"
            reference = (fixtures / f"{label}.tsv").read_bytes()
            require(sha256(reference).hexdigest() == digest, f"{label}: job 546 capture changed")
            fields = differences(reference, normal[surface])
            require(not fields, f"{label}: mismatched fields {sorted(fields)}")
            require(reference == normal[surface], f"{label}: trace bytes differ")
            if surface == "device":
                require(differences(reference, wrong[surface]) == {(1, "value"), (10, "value")},
                        f"{label}: fault must change exactly the maximum threads and warp size values")
            else:
                require(reference == wrong[surface], f"{label}: fault changed the host trace")
        for attribute, (status, value) in parse(normal[surface]).items():
            print(f"{mode} {surface} {attributes[attribute]}: status={status} value={value}")

print("Both modes: swapped device values caught with all statuses and host controls intact.")
