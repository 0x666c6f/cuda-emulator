"""Compare the installed #194 entry points to the retained GB10 records."""
from hashlib import sha256
import lzma
from pathlib import Path
import runpy
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ORACLE = runpy.run_path(str(HERE / "reference.py"))


def main():
    binary, arm = sys.argv[1:]
    assert arm in ("nominal", "swap")
    words = list(ORACLE["cases"]())
    inputs = b"".join(words)
    capture = lzma.decompress((HERE / "gb10.xz").read_bytes())
    assert sha256(inputs).hexdigest() == "4bb0fc5984f6553d725db5e447b9a4b503e996b12b038f464beaa2e961d2ad18"
    assert sha256(capture).hexdigest() == "a26d3e6f647f6464331e624fbbb142ffdd62f2ac9fe721fc586f6d01d7d94531"
    got = subprocess.run([binary], input=inputs, capture_output=True, check=True, timeout=12).stdout
    assert len(got) == len(capture) == 131072 * 32

    parse = ORACLE["OUT"].iter_unpack
    counts = [0] * 6
    zeros = []
    double_zeros = []
    asym_join = 0
    for i, (raw, expected, actual) in enumerate(zip(words, parse(capture), parse(got))):
        assert expected == ORACLE["expected"](raw), i
        f, hi, lo, _, d = ORACLE["IN"].unpack(raw)
        asym_join += hi != lo
        if f in (0, 0x80000000):
            zeros.append((f, actual[0], actual[1]))
        if d in (0, 0x8000000000000000):
            double_zeros.append((d, actual[2], actual[3], actual[4]))
        for j, (a, b) in enumerate(zip(actual, expected)):
            if a != b:
                counts[j] += 1
        if arm == "swap":
            assert actual[:5] == expected[:5] and actual[5] == (lo << 32 | hi), i
    assert sorted(zeros) == [(0, 0, 0), (0x80000000, 0x80000000, 0)]
    assert double_zeros == [(0, 0, 0, 0), (1 << 63, 1 << 63, 1 << 31, 0)]
    assert asym_join == 131071
    assert counts == [0, 0, 0, 0, 0, 131071 if arm == "swap" else 0], counts
    print(f"{arm}: checked 131072 records, 786432 results, mismatches by operation {counts}")
    print("FP32 and FP64 signed zeros preserved by bit access. FP32 zeros saturate to +0.")
    if arm == "swap":
        print("Swapped-half fault rejected on all 131071 asymmetric joins")


if __name__ == "__main__":
    main()
