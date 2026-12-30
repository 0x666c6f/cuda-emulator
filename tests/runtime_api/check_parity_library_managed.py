"""Compare CUDA library .attribute(.managed) globals with the unchanged GB10 probe."""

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
        (b"no_ctx_managed 0 4 500", b"no_ctx_managed 500 0 500"),
        (b"ctx1_managed 0 4 12345 12345 g_of_m=0 same_g_m=1 attr=0,1,0,2",
         b"ctx1_managed 0 4 12345 12345 g_of_m=500 same_g_m=0 attr=0,1,0,2"),
        (b"ctx2_managed 0 4 same_ptr=1 val=77777", b"ctx2_managed 0 4 same_ptr=0 val=12345"),
        (b"rt_managed 0 4 same_ptr=1 g_as_m=500", b"rt_managed 500 0 same_ptr=0 g_as_m=500"),
    ]
    for good, bad in controls:
        assert good in golden, f"expected row missing from golden: {good!r}"
        assert actual != golden.replace(good, bad, 1), f"negative control not detected: {bad!r}"
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
