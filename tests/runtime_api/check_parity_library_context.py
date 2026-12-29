"""Compare CUDA library per-context isolation and attributes with the unchanged GB10 probe."""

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

    # Negative controls: regressions that used to occur before per-context library isolation.
    controls = [
        (b"same_module_kernel_function_global 0 1 0 0", b"same_module_kernel_function_global 1 1 1 1"),
        (b"data_first_second_first_again_second_after_destroy 42 42 61 42",
         b"data_first_second_first_again_second_after_destroy 42 61 61 61"),
        (b"smem_before_override_second_new_third_device 49152 73728 81920 81920",
         b"smem_before_override_second_new_third_device 49152 81920 81920 81920"),
        (b"primary_reset 0 0 1 0 400 0 42", b"primary_reset 0 400 0 400 400 0 42"),
    ]
    for good, bad in controls:
        assert good in golden, f"expected row missing from golden: {good!r}"
        assert actual != golden.replace(good, bad, 1), f"negative control not detected: {bad!r}"
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
