# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py PROGRAM [states]  compares the program's answers with golden.txt, in six orders of the warps. The program with the race check has no `states`
python3 -IB check.py --freeze OUTPUT  prints golden.txt from the output of a run on the GPU

golden.txt has a SHA-256 for each kernel, of the bytes a GB10 gave."""
import concurrent.futures, hashlib, os, pathlib, subprocess, sys

ORDERS = "legacy ascending descending seeded:1 seeded:2 interleaved:5".split()


def digests(text):
    bytes_of = {}
    for line in text.splitlines():
        name, at, data = line.split()
        have = bytes_of.setdefault(name, bytearray())
        if int(at) != len(have): sys.exit(f"FAIL {name}: a line is missing before {at}")
        have += bytes.fromhex(data)
    return {name: f"{len(b)} {hashlib.sha256(b).hexdigest()}" for name, b in bytes_of.items()}


if sys.argv[1] == "--freeze":
    for name, digest in digests(open(sys.argv[2]).read()).items(): print(name, digest)
    sys.exit()
golden = dict(l.split(" ", 1) for l in (pathlib.Path(__file__).parent / "golden.txt").read_text().splitlines())
for name in sys.argv[2:]: del golden[name]


def run(order):
    done = subprocess.run([sys.argv[1]], capture_output=True, text=True, env={**os.environ, "CUDA_EMU_WARP_ORDER": order}, timeout=80)
    if done.returncode: return [f"stopped: {done.stderr.strip()}"]
    got = digests(done.stdout)
    return [name for name in golden.keys() | got.keys() if golden.get(name) != got.get(name)]


with concurrent.futures.ThreadPoolExecutor(3) as pool: results = list(pool.map(run, ORDERS))
for order, wrong in zip(ORDERS, results): print(f"{order}: {', '.join(sorted(wrong)) + ' WRONG' if wrong else f'{len(golden)} kernels as on a GB10'}")
sys.exit(any(results))
