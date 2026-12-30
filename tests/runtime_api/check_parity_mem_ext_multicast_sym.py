"""Compare async symbol copies, external memory/semaphores, multicast bind, TensorMap Im2colWide, and logs with GB10."""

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
        # 1. Async symbol out-of-bounds must return 1 (cudaErrorInvalidValue), not pre-fix 13 (InvalidSymbol)
        (b"sym_async r=0,0,0 oob=1 hash=5ac68dca66f2095d",
         b"sym_async r=0,0,0 oob=13 hash=5ac68dca66f2095d"),
        # 2. Async symbol payload hash must match GB10 byte-for-byte
        (b"sym_async r=0,0,0 oob=1 hash=5ac68dca66f2095d",
         b"sym_async r=0,0,0 oob=1 hash=0000000000000000"),
        # 3. Driver external memory/semaphore invalid opaque fd must return 999 (CUDA_ERROR_UNKNOWN)
        (b"ext_cu mem=1,999,1,1 sem=1,999,1,1,1,1,1",
         b"ext_cu mem=1,1,1,1 sem=1,1,1,1,1,1,1"),
        # 4. Multicast bind must return 801 (NOT_SUPPORTED) on GB10, not pre-fix 1 (INVALID_VALUE)
        (b"mc_tm mc_bind=801 tm_wide=1,1,1,0 logs=0,1",
         b"mc_tm mc_bind=1 tm_wide=1,1,1,0 logs=0,1"),
        # 5. TensorMap Im2colWide must reject SWIZZLE_NONE with 1, not pre-fix 0
        (b"mc_tm mc_bind=801 tm_wide=1,1,1,0 logs=0,1",
         b"mc_tm mc_bind=801 tm_wide=1,1,0,0 logs=0,1"),
    ]
    for good, bad in controls:
        assert good in golden, f"expected row missing from golden: {good!r}"
        assert actual != golden.replace(good, bad, 1), f"negative control not detected: {bad!r}"
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
