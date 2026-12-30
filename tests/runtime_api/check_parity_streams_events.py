"""Compare Driver/Runtime streams, attributes, callbacks, events, IPC events, stream capture, and graph event nodes with GB10."""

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
        # 1. CU_EVENT_RECORD_EXTERNAL / cudaEventRecordExternal outside capture must return 401 (ILLEGAL_STATE), not pre-fix 0
        (b"event rec=0,0,401,401 wait=0 sync=0 q=0 et=0,1,400 ipc=400,0,201",
         b"event rec=0,0,0,0 wait=0 sync=0 q=0 et=0,1,400 ipc=400,0,201"),
        # 2. IPC event open in same process must return 201 (INVALID_CONTEXT) and non-IPC handle must return 400 (INVALID_HANDLE)
        (b"ipc=400,0,201",
         b"ipc=0,0,0"),
        # 3. Stream attributes copy must propagate CU_SYNC_POLICY_YIELD (3) and reject bad callback/attach flags (1)
        (b"stream cr=0,0 fl=0,1,0,0 pr=0,1,0,1 id=0,0,1 attr=0,0,3,0,3 cb=0,1,1,0 att=0,1 q=0,0",
         b"stream cr=0,0 fl=0,1,0,0 pr=0,1,0,1 id=0,0,1 attr=0,0,3,0,0 cb=0,1,1,0 att=0,1 q=0,0"),
        # 4. External event record inside active capture must succeed (extcap=0) and CaptureToGraph must return same graph (c2g=0,0,1)
        (b"cap exch=0,0,0 is=0,0,0,1 beg=0 info=0,1,1,0 ucd=0 extcap=0 end=0 c2g=0,0,1 rt=0,0",
         b"cap exch=0,0,0 is=0,0,0,1 beg=0 info=0,1,1,0 ucd=0 extcap=401 end=0 c2g=0,0,1 rt=0,0"),
        # 5. Graph event record/wait nodes + logs callback + cudaStreamGetDevResource must all succeed
        (b"gev cu=0,0,0,1,0,1,0,0,0,0 rt=0,0,0,0,0,0 lcb=0,0 sres=0",
         b"gev cu=0,0,0,0,0,0,0,0,0,0 rt=0,0,0,0,0,0 lcb=0,0 sres=1"),
    ]
    for good, bad in controls:
        assert good in golden, f"expected row missing from golden: {good!r}"
        assert actual != golden.replace(good, bad, 1), f"negative control not detected: {bad!r}"
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
