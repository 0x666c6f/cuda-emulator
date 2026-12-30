# SPDX-License-Identifier: Apache-2.0
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

fixtures = Path(__file__).with_name("fixtures")
digest = "852dd0d8c468dfa757526b61e90355886f0b5bc5d3a706b0f320656c367c1cd8"
apis = ("cudaGetDevice", "cudaGetDeviceCount")


def require(condition, reason):
    if not condition:
        raise SystemExit(reason)


def parse(trace):
    lines = [line.split("\t") for line in trace.decode("ascii").splitlines()]
    require(len(lines) == 3 and lines[0] == ["api", "status", "value"] and
            all(len(row) == 3 for row in lines[1:]) and tuple(row[0] for row in lines[1:]) == apis,
            "Unexpected query trace")
    return {api: (int(status), int(value)) for api, status, value in lines[1:]}


def differences(expected, observed):
    left, right = parse(expected), parse(observed)
    return {(api, field) for api in apis for i, field in enumerate(("status", "value"))
            if left[api][i] != right[api][i]}


def reference(mode, surface):
    raw = (fixtures / f"{mode}-{surface}.tsv").read_bytes()
    require(sha256(raw).hexdigest() == digest, f"{mode} {surface}: job 526 changed")
    return raw


def replay(*args):
    with tempfile.TemporaryDirectory() as work:
        host = Path(work) / "host.tsv"
        process = subprocess.run([sys.argv[1], str(host), *args], capture_output=True, timeout=5)
        require(process.returncode == 0 and not process.stderr, f"CPU replay failed: {process.stderr!r}")
        return process.stdout, host.read_bytes()


normal_device, normal_host = replay()
wrong_device, wrong_host = replay("--swap-device-outputs")
for mode in ("legacy", "per-thread"):
    device, host = reference(mode, "device"), reference(mode, "host")
    require(normal_device == device, f"{mode}: device differs in {differences(device, normal_device)}")
    require(normal_host == host, f"{mode}: host differs in {differences(host, normal_host)}")
    require(differences(device, wrong_device) == {(api, "value") for api in apis},
            f"{mode}: swapped values escaped the comparator or changed a status")
    require(wrong_host == host, f"{mode}: swapped values affected the host control")
    print(f"{mode}: device ordinal 0 and count 1 both returned status 0. Separate host trace matched.")
print("Swapped-output control caught both wrong device values with unchanged statuses and host output.")
