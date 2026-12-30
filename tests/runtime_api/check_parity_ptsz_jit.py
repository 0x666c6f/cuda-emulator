"""Compare CUDA_API_PER_THREAD_DEFAULT_STREAM (_ptsz) and cuModuleLoadDataEx JIT options with GB10."""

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
        (b"ptsz_get_proc 0 0 diff_sctx=1 0 0 diff_hf=1", b"ptsz_get_proc 0 0 diff_sctx=0 0 0 diff_hf=0"),
        (b"jit_mod_load ok=0 ok_err_len=0 wall_ok=0 bad=200 bad_has_err=1",
         b"jit_mod_load ok=0 ok_err_len=0 wall_ok=0 bad=200 bad_has_err=0"),
        (b"jit_mod_load ok=0 ok_err_len=0 wall_ok=0 bad=200 bad_has_err=1",
         b"jit_mod_load ok=0 ok_err_len=0 wall_ok=1 bad=200 bad_has_err=1"),
        (b"jit_bad_opt 1", b"jit_bad_opt 0"),
    ]
    for good, bad in controls:
        assert good in golden, f"expected row missing from golden: {good!r}"
        assert actual != golden.replace(good, bad, 1), f"negative control not detected: {bad!r}"
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
