"""Replay GB10 captures for six FP8 and nine UE8M0 packed forms."""
from hashlib import sha256
import lzma
from pathlib import Path
import runpy
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def capture(file, expected):
    data = lzma.decompress((HERE / file).read_bytes())
    assert sha256(data).hexdigest() == expected
    return data


def compare(name, expected, actual, shift, swapped):
    assert len(expected) == len(actual)
    count = 0
    mask = (1 << shift) - 1
    for (want,), (got,) in zip(struct.iter_unpack("<I", expected), struct.iter_unpack("<I", actual)):
        other = (want & mask) << shift | (want >> shift)
        assert got == (other if swapped else want), (name, f"{want:08x}", f"{got:08x}")
        count += got != want
    assert (count > 0) == swapped, (name, count)
    print(f"{name}: {len(actual)//4} words, {count} differences versus GB10")
    return count


def main():
    fp8, ue, arm = sys.argv[1:]
    assert arm in ("nominal", "swap")
    swapped = arm == "swap"
    ref = runpy.run_path(str(HERE / "fp8_reference.py"))
    n, inputs = ref["packet"]()
    ref["verify"](inputs, ref["INPUT"])
    fp8_gold = capture("fp8-gb10.xz", ref["DEVICE"])
    ue_gold = capture("scales-gb10.xz", "61cf9db1d18951ad58db2e0810a99257a034adabb8f42ccaf4ee4517dc106d85")
    fp8_out = subprocess.run([fp8], input=inputs, capture_output=True, check=True, timeout=15).stdout
    ue_out = subprocess.run([ue], capture_output=True, check=True, timeout=15).stdout
    assert len(fp8_out) == 402108 * 4 and len(ue_gold) == len(ue_out) == 1138912 * 4

    if not swapped:
        ref["compare"](n, inputs, fp8_out, fp8_gold)
    start = 0
    fp8_diff = 0
    for label, rows, shift in (("FP32 narrow", n, 8), ("FP16 narrow", 131072, 8), ("FP16 expand", 65536, 16)):
        end = start + rows * 8
        for slot, fmt in enumerate(("E4M3", "E5M2")):
            def column(data):
                return b"".join(data[i:i+4] for i in range(start+slot*4, end, 8))
            fp8_diff += compare(f"{fmt} {label}", column(fp8_gold), column(fp8_out), shift, swapped)
        start = end
    assert fp8_diff == (401560 if swapped else 0)

    start = 0
    ue_diff = 0
    for label, rows in (("FP32", 6200), ("BF16", 262144)):
        end = start + rows * 16
        for slot, mode in enumerate(("rz", "rp", "rz.sat", "rp.sat")):
            def column(data):
                return b"".join(data[i:i+4] for i in range(start+slot*4, end, 16))
            ue_diff += compare(f"UE8M0 {label} {mode}", column(ue_gold), column(ue_out), 8, swapped)
        start = end
    count = compare("UE8M0 expand BF16", ue_gold[start:], ue_out[start:], 16, swapped)
    assert count == (65280 if swapped else 0)
    assert ue_diff + count == (1134448 if swapped else 0)


if __name__ == "__main__":
    main()
