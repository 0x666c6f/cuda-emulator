"""Compare the pinned W2 host selector and one threshold mutant to frozen traces."""

import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
RUST = "fb4031d94606704e98dcc0dbf212eeaa21a678812ea3534a88fb5ce7abad8be8"
CUDA = "2814e8211429f144d0fd8c3843d5a630b7e2fcbdc0dd4b0a28498709aa63464f"

# Each row lists (lines, queue) = 00, 01, 10, 11. D = dependent line.
ROUTES = {
    1: "TTDD",
    2: "TTLL",
    600: "TTLL",
    601: "TGLL",
    700: "TGLL",
}
LAUNCH = {
    "T": "columns<1,2,{crowded}> dep=0",
    "L": "columns<0,4,{crowded}> dep=0",
    "D": "columns<0,4,{crowded}> dep=1",
    "G": "gemm",
}


def pinned(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"source pin mismatch: {path}")
    return data.decode("utf-8").splitlines(keepends=True)


def selector(root):
    crate = root / "crates/sparkplug-cuda"
    pinned(crate / "tests/columns.rs", RUST)
    cu = pinned(crate / "kernels/k08_columns.cu", CUDA)
    # Source lines 61, 423 and 761-770. No kernel or launch helper bodies.
    code = cu[60] + cu[422] + "".join(cu[760:770])
    if code.count("a->rows > kPassRows") != 1:
        raise ValueError("expected exactly one threshold comparison")
    return code


def predictions(version):
    for rows, routes in ROUTES.items():
        for crowded in (0, 1):
            for index, key in enumerate(routes):
                lines, queue = divmod(index, 2)
                launch = LAUNCH[key].format(crowded=crowded)
                nxt = ("null", "counter")[queue]
                status = 23 if key == "G" else 17
                yield (
                    f"{version} {rows} {crowded} {lines} {queue} stage(K08 columns) "
                    f"{launch} rt=1 h=1 rows={rows} next={nxt} status={status}"
                )


def verify(want, trace):
    if len(trace) != len(want):
        raise ValueError(f"expected {len(want)} records, got {len(trace)}")
    differences = [(w, g) for w, g in zip(want, trace) if w != g]
    # Require the exact two changed calls, including both return values.
    red = []
    for crowded in (0, 1):
        prefix = f"mutant 600 {crowded} 0 1 stage(K08 columns) "
        args = " rt=1 h=1 rows=600 next=counter status="
        red.append(
            (
                prefix + f"columns<1,2,{crowded}> dep=0" + args + "17",
                prefix + "gemm" + args + "23",
            )
        )
    if differences != red:
        raise ValueError(f"unexpected differences: {differences!r}")
    for expected, observed in differences:
        print(f"REJECT expected {expected}\n       observed {observed}")
    print("PASS 40 original matches, 2 predicted mutant rejections, 38 mutant matches")


def main():
    want = [line for version in ("base", "mutant") for line in predictions(version)]
    code = selector(Path(sys.argv[1]))
    with tempfile.TemporaryDirectory(prefix="w2-route-") as tmp:
        work = Path(tmp)
        (work / "original.inc").write_text(code)
        (work / "mutant.inc").write_text(code.replace("a->rows >", "a->rows >=", 1))
        binary = work / "record"
        subprocess.run(
            [
                "g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                "-I", work, HERE / "record.cpp", "-o", binary,
            ],
            check=True,
            timeout=60,
        )
        result = subprocess.run([binary], check=True, stdout=subprocess.PIPE, timeout=10)
        print("ordered trace sha256", hashlib.sha256(result.stdout).hexdigest())
        verify(want, result.stdout.decode("ascii").splitlines())


if __name__ == "__main__":
    main()
