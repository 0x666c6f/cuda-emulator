"""Compare complete MXFP4 tile traces including every NaN payload."""
from hashlib import sha256
import lzma
from pathlib import Path
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CAPTURES = (
    ("initial", "b641d802576bae6b8ec8f756fdb06e548bf98cdcdf691e5ac8dafd176514b614",
     "f147aabed0cba9305fb3c1fed44cb1010d916b2332aee6bbcebae8c56207d9e8", 0),
    ("second", "4e87d28a6636cdb79b32531ae94cdfd107b40f46d4a57eba7d495ab9075e4f54",
     "b8ad328eb5ee8abfe7d82fa63f65c25bad7ed4e1f9c7cf71cd36ff31a8a5a177", 4467),
    ("third", "ac920e137a65f11c9bf868171700c255b680f5df0442eea3e14a8c12dcef4be7",
     "7c22d3caebfc2b4558c5be49aee214bc85a922cf8b32cabc76e39940aaaeaa6c", 38496),
)


def packets(data):
    assert len(data) == 2048 * 1544
    out = bytearray()
    for frame in struct.iter_unpack("<386I", data):
        selector, mode = frame[:2]
        assert selector < 32 and mode < 2
        out.extend(struct.pack("<I", selector))
        for i in range(2, 386, 12):
            # Capture lane layout is C,A,B,SA,SB. Installed consumer has C last.
            out.extend(struct.pack("<12I", *frame[i+4:i+12], *frame[i:i+4]))
    return out


def read(name, expect):
    data = lzma.decompress((HERE / f"{name}.xz").read_bytes())
    assert sha256(data).hexdigest() == expect, name
    return data


def main():
    binary, arm = sys.argv[1:]
    total_nans = 0
    rejected = []
    assert arm in ("nominal", "fault")
    for name, input_hash, output_hash, fault_count in CAPTURES:
        data = packets(read(f"{name}-input", input_hash))
        want = read(f"{name}-gb10", output_hash)
        got = subprocess.run([binary, "grouped"], input=data, capture_output=True,
                             check=True, timeout=25).stdout
        assert len(want) == len(got) == 262144 * 4
        wrong = 0
        nans = 0
        first = None
        for i, ((a,), (b,)) in enumerate(zip(struct.iter_unpack("<I", got), struct.iter_unpack("<I", want))):
            if (b & 0x7fffffff) > 0x7f800000:
                assert a == b, (name, i, "NaN payload", a, b)
                nans += 1
            if a != b:
                wrong += 1
                if first is None:
                    first = (i // 128, i // 4 % 32, i % 4, b, a)
        count = fault_count if arm == "fault" else 0
        if wrong != count:
            rejected.append(f"{name}: expected {count} differences, got {wrong}")
        total_nans += nans
        print(f"{arm} {name}: 262144 words, {nans} NaN words, {wrong} differences")
        if first:
            tile, lane, reg, b, a = first
            print(f"  first at tile {tile}, lane {lane}, register {reg}: GB10 {b:08x}, CPU {a:08x}")
    assert total_nans == 11236
    if rejected:
        sys.exit("\n".join(rejected))


if __name__ == "__main__":
    main()
