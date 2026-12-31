# SPDX-License-Identifier: Apache-2.0
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

fixtures = Path(__file__).with_name("fixtures")
digests = {
    "device": "6477c4e67ee9d2d95dc7b07c481f92b6a46c4e7b80a20ad3cfb2b8a223fd07e3",
    "host": "752c14af3abc5ffcd1cbeb7d6dc38a9cf081da4bb5c24d228d2aa3ba2eaa117b",
}
markers = (
    b"child-output\tidle\t0\t-99",
    b"child-output\tdefault-child\t1\t42",
    b"child-output\tfire-and-forget-child\t1\t73",
)


def require(condition, reason):
    if not condition:
        raise SystemExit(reason)


def expected(mode, surface):
    raw = (fixtures / f"{mode}-{surface}.tsv").read_bytes()
    require(sha256(raw).hexdigest() == digests[surface], f"{mode} {surface}: job 503 changed")
    return raw


for mode in ("legacy", "per-thread"):
    with tempfile.TemporaryDirectory() as work:
        host = Path(work) / "host.tsv"
        observed = subprocess.run([sys.argv[1], str(host)], capture_output=True, timeout=5)
        require(observed.returncode == 0 and not observed.stderr, f"CPU replay failed: {observed.stderr!r}")
        require(observed.stdout == expected(mode, "device"), f"{mode}: device trace mismatch")
        require(host.read_bytes() == expected(mode, "host"), f"{mode}: host trace mismatch")
        rows = observed.stdout.splitlines()[1:]
        reads = [row.split(b"\t")[2:] for row in rows if not row.startswith(b"child-output")]
        require(len(reads) == 6 and all(row == [b"0"] * 5 for row in reads),
                "Expected 30 ordered successful device reads")
        require(tuple(row for row in rows if row.startswith(b"child-output")) == markers,
                "Child ran more than once, wrote the wrong marker, or touched the idle guard")
        print(f"{mode}: 30 device reads, both one-time child markers, idle guard and separate host trace matched.")
control = subprocess.run([sys.argv[1], "--seed-shared-slot"], capture_output=True, timeout=5)
require(control.returncode == 1 and not control.stdout and
        control.stderr == b"host sentinel leaked into device reads\n",
        "Shared-slot control escaped the isolation check")
print("Synthetic shared-slot fault detected.")
