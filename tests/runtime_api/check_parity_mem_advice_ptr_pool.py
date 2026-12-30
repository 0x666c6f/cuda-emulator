"""Compare managed memory advice, pointer attributes, pinned/registered host memory, and Driver MemPools with GB10."""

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
        (b"host_mem ah=0 ha=0 hgdp=0 dev_nz=1 fl=0,2,0,2 reg=0,712,0,2 unreg=0,713",
         b"host_mem ah=0 ha=0 hgdp=0 dev_nz=1 fl=0,0,0,3 reg=0,712,0,2 unreg=0,713"),
        (b"ptr_attrs pset=0 dev=0,2,0,0,1 host=0,1,0 unreg=0,0,0",
         b"ptr_attrs pset=0 dev=0,2,0,0,1 host=0,1,0 unreg=1,99,99"),
        (b"managed_adv r=0,0,0,0 rgs=0 vals=1,0,0,0",
         b"managed_adv r=0,0,0,0 rgs=0 vals=0,-2,-2,-2"),
        (b"managed_unset_rt r=0,0,0 rgs=0 vals=0,-2,-1",
         b"managed_unset_rt r=0,0,0 rgs=0 vals=1,0,0"),
        (b"mempool gdp=0 gmp=0 same_def=1 dest_def=1 create=0 smp=0 same_cust=1 thr=0,0,1048576 acc=0,0,3 alloc=0 live=1 free=0 trim=0 after=0 dest=0",
         b"mempool gdp=0 gmp=0 same_def=1 dest_def=0 create=0 smp=0 same_cust=1 thr=0,0,1048576 acc=0,0,3 alloc=0 live=1 free=0 trim=0 after=0 dest=0"),
    ]
    for good, bad in controls:
        assert good in golden, f"expected row missing from golden: {good!r}"
        assert actual != golden.replace(good, bad, 1), f"negative control not detected: {bad!r}"
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
