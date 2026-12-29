# SPDX-License-Identifier: Apache-2.0
import csv
from hashlib import sha256
from pathlib import Path
import resource
import signal
import subprocess
import sys


def require(condition, reason):
    if not condition:
        raise SystemExit(reason)


def run(executable, *args):
    return subprocess.check_output([executable, *args], timeout=15)


fixtures = Path(__file__).with_name("fixtures")
digest = "9de339888ee4efcb290b476d111518b5c108589f405e53e0e01a23d8541f0f61"
with (fixtures / "inputs.tsv").open() as source:
    manifest = list(csv.DictReader(source, delimiter="\t"))
codes = [int(row["code"]) for row in manifest]
require(len(codes) == len(set(codes)) == 143 and
        sum(row["kind"] == "declared" for row in manifest) == 139, "unexpected manifest")
unmeasured = []
with (fixtures / "uncaptured.tsv").open() as source:
    for row in csv.DictReader(source, delimiter="\t"):
        values = range(int(row["first"]), int(row["last"]) + 1)
        require(len(values) == int(row["count"]), "incorrect range count")
        unmeasured.extend(values)
require(unmeasured == sorted(set(range(1 << 14)) - set(codes)) and len(unmeasured) == 16241,
        "unmeasured ranges differ from the capture complement")
baseline, legacy, per_thread, wrong = sys.argv[1:]
host = run(baseline, "--host")
require(len(host.splitlines()) == 16384 and
        sha256(host).hexdigest() == "58dd05dfed45f1989ee00a12f1aab020a8f2105540b4f98281ac185eefd0ad19",
        "original host baseline changed")

for mode, exe in (("legacy", legacy), ("per-thread", per_thread)):
    golden = (fixtures / f"gb10-{mode}.tsv").read_bytes()
    require(sha256(golden).hexdigest() == digest, f"{mode}: GB10 capture changed")
    require([int(row.split(b"\t")[0]) for row in golden.splitlines()[1:]] == codes,
            "capture order differs from manifest")
    require(run(exe) == golden, f"{mode}: device bytes, lengths, or nullness differ")
    require(run(exe, "--host") == host, f"{mode}: host behavior changed")
    print(f"{mode}: 139 declared values and 4 controls byte-identical to GB10, 16,384 host rows unchanged")

golden = (fixtures / "gb10-legacy.tsv").read_bytes()
original = b"756e6b6e6f776e206572726f72"
wrong_text = b"756e6b6e6f776e206572726f7a"
require(golden.count(original) == 1, "expected one cudaErrorUnknown description")
seeded = run(wrong)
require(seeded != golden and seeded == golden.replace(original, wrong_text, 1),
        "wrong device string escaped byte comparison")
require(run(wrong, "--host") == host, "negative control affected the host")
# One byte, not 0, keeps the kernel from starting the host's crash reporter for each abort.
resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
outside = subprocess.run([legacy, "--unmeasured"], capture_output=True, timeout=15)
require(outside.returncode == -signal.SIGABRT and
        b"device error text outside the captured GB10 inputs" in outside.stderr,
        "an unmeasured device status failed to stop with the expected diagnostic")
print("Detected one wrong device byte at code 999, with unchanged length, nullness and host output.")
print("An unmeasured device code stopped with a diagnostic.")
