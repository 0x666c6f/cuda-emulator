"""Compare JIT file linking, legacy shared-size limits, and Driver/Runtime Graph Node Get/Set/ExecSet Params with GB10."""

import difflib
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import two_at_once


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
        # 1. cuLinkAddFile missing (301), invalid PTX (200), post-complete (1), and cuFuncSetSharedSize OOB (1) / null (400)
        (b"jit link=301,200,0,0,1 mod=0,0 shm=0,1,400",
         b"jit link=1,1,0,0,0 mod=0,0 shm=0,0,400"),
        # 2. cuGraphNodeSetParams / cuGraphExecNodeSetParams type mismatch must return 1 (INVALID_VALUE), not pre-fix 801
        (b"mis=1,1,1",
         b"mis=1,801,801"),
        # 3. Driver ExecSetParams must update Host, Memcpy, Memset, and Generic node outputs (11->211, 22222222->11111111, 44444444->55555555)
        (b"v=11,211,22222222,44444444,11111111,55555555",
         b"v=11,22,22222222,44444444,22222222,44444444"),
        # 4. Runtime ExecSetParams (including ChildGraph + ToSymbol/FromSymbol) must update outputs (21->321, aaaa0001->bbbb0001)
        (b"v=21,321,aaaa0001,bbbb0001",
         b"v=21,42,aaaa0001,aaaa0001"),
        # 5. External semaphore & batch mem-op null-node param queries must return 1 (INVALID_VALUE)
        (b"err=1,1,1,1,1,1,1,1,1",
         b"err=0,0,0,0,0,0,0,0,0"),
    ]
    for good, bad in controls:
        assert good in golden, f"expected row missing from golden: {good!r}"
        assert actual != golden.replace(good, bad, 1), f"negative control not detected: {bad!r}"
    two_at_once.check(binary, golden)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
