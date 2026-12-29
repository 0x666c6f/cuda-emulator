"""Compare Driver IPC memory handles, Driver/Runtime Peer & 3D Peer copies, and Batch memcpy/prefetch/discard with GB10."""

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
        # 1. IPC open_same must return 201 (CUDA_ERROR_INVALID_CONTEXT), not 0
        (b"ipc dev=0 man=1 host=1 open_same=201 close_bad=1",
         b"ipc dev=0 man=1 host=1 open_same=0 close_bad=1"),
        # 2. Peer / 3D Peer copy payload hash must match GB10 byte-for-byte
        (b"peer d2d=0,0,0,0 cu=0,0,0,0 rt=0,0,101,0,0,101 hash=578bc3b5e3e7cd5d",
         b"peer d2d=0,0,0,0 cu=0,0,0,0 rt=0,0,101,0,0,101 hash=0000000000000000"),
        # 3. Driver batch memcpy must reject legacy NULL / CU_STREAM_LEGACY with 1 (pre-fix bug returned 0)
        (b"batch_cu 1d=1,1,0,0 3d=1,0,0",
         b"batch_cu 1d=0,0,0,0 3d=0,0,0"),
        # 4. Runtime batch memcpy must reject NULL stream and match GB10 payload hash
        (b"batch_rt 1d=1,0 3d=1,0 hash=a45460f6457b6445",
         b"batch_rt 1d=0,0 3d=0,0 hash=a45460f6457b6445"),
        # 5. Driver batch prefetch/discard must reject NULL stream and non-managed device pointers with 1
        (b"mops_cu pref=1,0,0,1 disc=1,0,0,1 dpref=1,0",
         b"mops_cu pref=0,0,0,0 disc=0,0,0,0 dpref=0,0"),
    ]
    for good, bad in controls:
        assert good in golden, f"expected row missing from golden: {good!r}"
        assert actual != golden.replace(good, bad, 1), f"negative control not detected: {bad!r}"
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
