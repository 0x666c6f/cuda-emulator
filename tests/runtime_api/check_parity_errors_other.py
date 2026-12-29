"""Compare remaining device P2P/atomic/UUID, multicast/checkpoint/coredump, and dev-resource/notification/logs APIs with GB10."""

import difflib
import subprocess
import sys
from pathlib import Path


def main(binary, golden_path):
    golden = Path(golden_path).read_bytes()
    actual = subprocess.check_output([binary])
    if actual != golden:
        sys.stderr.writelines(difflib.unified_diff(
            golden.decode().splitlines(keepends=True), actual.decode().splitlines(keepends=True),
            fromfile="GB10", tofile="emulator",
        ))
        return 1

    controls = [
        # 1. Multicast AddDevice/BindAddr/Unbind must return 801 (NOT_SUPPORTED) on GB10, not pre-fix 1 (INVALID_VALUE)
        (b"sys mc=801,801,801 ck=304,304,304 cd=1,1",
         b"sys mc=1,1,1 ck=304,304,304 cd=1,1"),
        # 2. Checkpoint ProcessLock/Checkpoint/Restore on pid=-1 must return 304 (OPERATING_SYSTEM), not 1
        (b"sys mc=801,801,801 ck=304,304,304 cd=1,1",
         b"sys mc=801,801,801 ck=1,1,1 cd=1,1"),
        # 3. Coredump Get/SetAttribute validation must return 1 (INVALID_VALUE), not 0
        (b"sys mc=801,801,801 ck=304,304,304 cd=1,1",
         b"sys mc=801,801,801 ck=304,304,304 cd=0,0"),
        # 4. cudaHostGetFlags on cudaHostAllocDefault must report mapped flag (2) on GB10, not 0
        (b"dev p2p=0,0,101,101,101 atom=0,1 uuid=0,1 init=0,101 cfg=0,0 hf=0,2",
         b"dev p2p=0,0,101,101,101 atom=0,1 uuid=0,1 init=0,101 cfg=0,0 hf=0,0"),
        # 5. cudaDevSmResourceSplitByCount must produce 2 groups, not 1
        (b"res get=0 split=0,2 desc=0 notif=0,0 logs=0,0",
         b"res get=0 split=0,1 desc=0 notif=0,0 logs=0,0"),
    ]
    for good, bad in controls:
        assert good in golden, f"expected row missing from golden: {good!r}"
        assert actual != golden.replace(good, bad, 1), f"negative control not detected: {bad!r}"
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
