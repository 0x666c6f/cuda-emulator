# SPDX-License-Identifier: Apache-2.0
"""python3 -IB check.py PROGRAM          compares the program's answers with golden.txt
python3 -IB check.py --freeze OUTPUT  prints golden.txt from the output of a run on the GPU

golden.txt has a SHA-256 for each function and memory, of the answers a GB10 gave for 16,384 inputs."""
import hashlib, pathlib, subprocess, sys

COUNT = 16384


def digests(out):
    at, found = 0, {}
    while at < len(out):
        end = out.index(b"\n", at)
        words = out[end + 1:end + 1 + 32 * COUNT]
        if len(words) != 32 * COUNT: sys.exit("FAIL the output is cut short")
        found[out[at:end].decode()] = hashlib.sha256(words).hexdigest()
        at = end + 1 + 32 * COUNT
    return found


if sys.argv[1] == "--freeze":
    for name, digest in digests(pathlib.Path(sys.argv[2]).read_bytes()).items(): print(digest, name)
    sys.exit()
got = digests(subprocess.run([sys.argv[1], "0", str(COUNT)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=60).stdout)
golden = dict(reversed(line.split(" ", 1)) for line in pathlib.Path(__file__).with_name("golden.txt").read_text().splitlines())
wrong = [name for name in sorted(golden.keys() | got.keys()) if golden.get(name) != got.get(name)]
for name in wrong: print(f"{name}: not the answers of the GPU")
print(f"{len(golden)} functions and memories, {len(wrong)} wrong")
sys.exit(bool(wrong))
