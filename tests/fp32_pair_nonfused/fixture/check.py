"""Compare the two lanes with GB10 and an independent integer rounding oracle."""
from hashlib import sha256
import lzma
from pathlib import Path
import runpy
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
MODES = ("rn", "rz", "rd", "ru")
OPS = [(op, mode) for op in ("add", "mul") for mode in MODES]
NAMES = [f"__f{op}2_{mode}" for op, mode in OPS]


def main():
    binary, arm = sys.argv[1:]
    digests = dict(x.split() for x in (HERE / "digests.txt").read_text().splitlines())
    data, gold = (lzma.decompress((HERE / f"{name}.xz").read_bytes()) for name in ("inputs", "gb10"))
    for name, blob in (("inputs", data), ("gb10", gold)):
        assert sha256(blob).hexdigest() == digests[name]
    assert len(data) == 65536 * 16 and len(gold) == 65536 * 64
    columns = dict(x.split() for x in (HERE / "golden.txt").read_text().splitlines())
    for i, name in enumerate(NAMES):
        col = b"".join(gold[j:j + 8] for j in range(8 * i, len(gold), 64))
        assert sha256(col).hexdigest() == columns[name], name
    actual = subprocess.run([binary, arm], input=data, capture_output=True, check=True, timeout=15).stdout
    assert len(actual) == len(gold)
    reference = runpy.run_path(str(HERE / "oracle.py"))["evaluate"]
    cases = zip(struct.iter_unpack("<4I", data), struct.iter_unpack("<16I", gold),
                struct.iter_unpack("<16I", actual))
    counts = [0, 0, 0]
    differences = []
    for row, (args, expected, got) in enumerate(cases):
        for i, (op, mode) in enumerate(OPS):
            for lane in (0, 1):
                j = 2 * i + lane
                word = expected[j]
                assert word == reference(args[lane], args[lane + 2], op, mode), (row, NAMES[i], lane)
                if got[j] != word:
                    differences.append((row, NAMES[i], lane, word, got[j]))
                if word in (0, 0x80000000):
                    counts[word >> 31] += 1
                elif (word & 0x7fffffff) < 0x800000:
                    counts[2] += 1
    if arm == "single-lane":
        assert differences == [(6, "__fmul2_rn", 1, 0x80000000, 0)], differences[:5]
        print("Rejected one word: row 6 __fmul2_rn lane y, GB10 80000000, CPU 00000000")
    else:
        assert not differences, differences[:5]
        print(f"Matched {len(gold)//4} GB10 words with the independent oracle")
        print(f"Output +0 {counts[0]}, -0 {counts[1]}, nonzero subnormals {counts[2]}")


if __name__ == "__main__":
    main()
