"""python3 -IB check.py PROGRAM 13.0|13.5 keep|ftz                   compares the program's samples with golden.txt, and has it check its named values
python3 -IB check.py PROGRAM 13.0|13.5 keep|ftz --all [JOBS]      compares its answers for all inputs
python3 -IB check.py PROGRAM 13.0|13.5 keep|ftz --freeze [JOBS]   prints the lines of golden.txt from a program that asks the GPU

A line of golden.txt has the toolkit, the mode, the set, the SHA-256 of a GB10's answers for the sample, and the one for all inputs: of the digests, as text,
of its parts, 16 for the first three sets and 256 for the others. The words are little-endian."""
import hashlib, os, pathlib, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
SETS = "norm order power ilogb lround lrint fabs abs".split()
WORDS = dict(zip(SETS, (2, 2, 1, 1, 2, 2, 1, 1)))
ALL = dict(zip(SETS, (1 << 24, 1 << 23, 1 << 24, 1 << 32, 1 << 32, 1 << 32, 1 << 32, 1 << 32)))


def sha(data): return hashlib.sha256(data).hexdigest()


def samples(program, what):
    out, at, found = subprocess.run([program, what], stdout=subprocess.PIPE, check=True, timeout=600).stdout, 0, {}
    while at < len(out):
        end = out.index(b"\n", at)
        name, size = out[at:end].decode().split()
        found[name] = sha(out[end + 1:end + 1 + int(size)])
        at = end + 1 + int(size)
    return found


def part(program, name, k):
    step, digests = min(1 << 24, ALL[name] // 16) * WORDS[name] * 4, []
    with subprocess.Popen([program, "all", str(SETS.index(name)), str(k)], stdout=subprocess.PIPE) as p:
        while block := p.stdout.read(step): digests.append(sha(block))
    if p.returncode or len(digests) * step != ALL[name] // 16 * WORDS[name] * 4: sys.exit(f"{name}: part {k} failed")
    return digests


def everything(program, jobs):
    with ThreadPoolExecutor(jobs) as pool: parts = list(pool.map(lambda a: part(program, *a), [(name, k) for name in SETS for k in range(16)]))
    return {name: sha("".join(sum(parts[16 * i:16 * i + 16], [])).encode()) for i, name in enumerate(SETS)}


def main():
    program, toolkit, mode, *rest = sys.argv[1:]
    jobs = int(rest[1]) if len(rest) > 1 else os.cpu_count()
    if rest[:1] == ["--freeze"]:
        sample, full = samples(program, "sample"), everything(program, jobs)
        for name in SETS: print(toolkit, mode, name, sample[name], full[name])
        return 0
    lines = [line.split() for line in pathlib.Path(__file__).with_name("golden.txt").read_text().splitlines()]
    golden = {name: (a, b) for t, m, name, a, b in lines if (t, m) == (toolkit, mode)}
    if list(golden) != SETS: return print("golden.txt lacks sets") or 1
    if rest[:1] == ["--all"]:
        full = everything(program, jobs)
        wrong = [f"{name}: not the answers of the GPU" for name in SETS if full[name] != golden[name][1]]
        return print(*wrong, f"{len(SETS)} sets, all inputs, {len(wrong)} wrong", sep="\n") or bool(wrong)
    sample = samples(program, "sample")
    wrong = [f"{name}: not the answers of the GPU" for name in SETS if sample.get(name) != golden[name][0]]
    wrong += [f"{name}: the control has the digest too" for name, digest in samples(program, "host").items() if digest == golden[name][0]]
    named = subprocess.run([program, "named"], stdout=subprocess.PIPE, text=True)
    print(*wrong, named.stdout.strip(), f"{len(SETS)} sets against the GPU's digests, {len(wrong)} wrong", sep="\n")
    return bool(wrong or named.returncode)


if __name__ == "__main__": sys.exit(main())
