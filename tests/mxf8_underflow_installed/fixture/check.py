"""Compare the two common-sum paths with retained GB10 gate 247."""
from array import array
from hashlib import sha256
import lzma
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    scalar, warp = (Path(arg).resolve() for arg in sys.argv[1:3])
    wrong_floor = sys.argv[3] == "ON"
    assert sys.byteorder == "little"
    capture = lzma.decompress(Path(__file__).with_name("gate247.xz").read_bytes())
    assert len(capture) == 4194304 * 4
    assert sha256(capture).hexdigest() == "23e5897d430c220b18bcbcadc4c6ea4a17506ebb463b98b80aa0a8be94c0cd91"
    expected = array("I", capture)
    records = [[0, 0, 0], [0, 0, 0]]
    for i, word in enumerate(expected):
        shape = (i >> 2) & 1
        if word == 0:
            records[shape][0] += 1
        elif word == 0x80000000:
            records[shape][1] += 1
        elif (word & 0x7fffffff) < 0x800000:
            records[shape][2] += 1
    print(f"GB10 counts [+0, -0, nonzero subnormal], E4M3 {records[0]}, BF16 {records[1]}")
    with tempfile.TemporaryDirectory(prefix="underflow-installed-") as directory:
        work = Path(directory)
        subprocess.run([scalar], cwd=work, check=True, timeout=60)
        inputs = (work / "replay.in").read_bytes()
        assert len(inputs) == 3 * len(capture)
        assert sha256(inputs).hexdigest() == "cef0a359ee25e9016bdaa7ea764ccc85b93671cf8b0e971807597213817534f0"
        subprocess.run([warp], cwd=work, check=True, timeout=75)
        scalar_words = (work / "scalar.out").read_bytes()
        warp_words = (work / "warp.out").read_bytes()
        for path, raw in (("scalar", scalar_words), ("warp", warp_words)):
            assert len(raw) == len(capture)
            if wrong_floor:
                differences = [0, 0]
                for i, (actual, want) in enumerate(zip(array("I", raw), expected)):
                    if actual != want:
                        differences[(i >> 2) & 1] += 1
                assert differences == [1144, 1152], (path, differences)
                print(f"{path}: wrong floor rejected, E4M3 {differences[0]}, BF16 {differences[1]}")
            else:
                assert raw == capture, f"{path}: GB10 mismatch"
                print(f"{path}: matched {len(expected)//2} E4M3 and {len(expected)//2} BF16 GB10 words")
        assert scalar_words == warp_words


if __name__ == "__main__":
    main()
