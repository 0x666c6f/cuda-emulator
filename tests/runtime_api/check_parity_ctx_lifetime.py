"""Compare Driver context lifetime, per-context config/limits, and context events with GB10."""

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
        (b"destroy_current dest=0 cur_null=1 dest2=709", b"destroy_current dest=0 cur_null=1 dest2=201"),
        (b"destroy_unstacked pop=0 pop_is_c1=1 dest=0 dest2=709", b"destroy_unstacked pop=0 pop_is_c1=1 dest=0 dest2=201"),
        (b"ctx_cfg r_sc2=0 r_sm2=0 cc2=1 cc3=0 sm2=1 sm3=1 prio=0,0,-5",
         b"ctx_cfg r_sc2=0 r_sm2=0 cc2=1 cc3=0 sm2=2 sm3=1 prio=0,0,-5"),
        (b"ctx_limits before=1024 r_set=0 c2_after=4096 c3=1024",
         b"ctx_limits before=1024 r_set=0 c2_after=4096 c3=4096"),
        (b"ctx_events q_unrec=0 el_unrec=400 ctx_rec=0 ctx_wait=0 sync=0 q_rec=0 el_notime=400 el_ok=0 ms_zero=1",
         b"ctx_events q_unrec=0 el_unrec=0 ctx_rec=0 ctx_wait=0 sync=0 q_rec=0 el_notime=0 el_ok=0 ms_zero=1"),
    ]
    for good, bad in controls:
        assert good in golden, f"expected row missing from golden: {good!r}"
        assert actual != golden.replace(good, bad, 1), f"negative control not detected: {bad!r}"
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
