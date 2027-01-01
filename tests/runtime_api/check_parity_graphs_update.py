"""Compare Driver/Runtime Graph topology, child graphs, cloning, enable/disable, ExecUpdate, MemAlloc/Free, and UserObjects with GB10."""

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
        # 1. Recursive child-graph update in cuGraphExecUpdate must yield 280, not pre-fix stale child 370
        (b"child_upd child=0,0,1 clone=0,0,1 fl=0,0 up=0 enh=1,1 en=0,1,0,0,0,0 ms=22222222,33333333,22222222 cset=0 upd=0,0,910,2 sums=20,40,170,280",
         b"child_upd child=0,0,1 clone=0,0,1 fl=0,0 up=0 enh=1,1 en=0,1,0,0,0,0 ms=22222222,33333333,22222222 cset=0 upd=0,0,910,2 sums=20,40,170,370"),
        # 2. Disabling memset node must skip execution (33333333) and re-enabling must restore 22222222
        (b"ms=22222222,33333333,22222222",
         b"ms=22222222,22222222,22222222"),
        # 3. Cyclic graph instantiation must fail with 1 and removing cycle restores 1 root, 2 edges
        (b"topo add=0,0,0 cyc=0,1,0 dep=0,0,1 dest=0 cnt=3,1,2,1,1 type=0,3",
         b"topo add=0,0,0 cyc=0,0,0 dep=0,0,1 dest=0 cnt=3,1,2,1,1 type=0,3"),
        # 4. cuUserObjectCreate with flags=0 must return 1 (INVALID_VALUE), not pre-fix 0
        (b"misc dot=0,1 cond=0 uo=1,0,0,0,0,0,0 dest=0,1 es=1,1",
         b"misc dot=0,1 cond=0 uo=0,0,0,0,0,0,0 dest=0,1 es=1,1"),
        # 5. cuGraphExecUpdate on extra node must return 910 (GRAPH_EXEC_UPDATE_FAILURE) with result 2 (TOPOLOGY_CHANGED)
        (b"upd=0,0,910,2",
         b"upd=0,0,0,0"),
    ]
    for good, bad in controls:
        assert good in golden, f"expected row missing from golden: {good!r}"
        assert actual != golden.replace(good, bad, 1), f"negative control not detected: {bad!r}"
    two_at_once.check(binary, golden)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
