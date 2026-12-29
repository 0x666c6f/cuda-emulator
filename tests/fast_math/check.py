"""python3 -IB check.py PROGRAM keep|ftz [JOBS]            compares the program's sample with golden.txt and with the special values below
python3 -IB check.py PROGRAM keep|ftz --every [JOBS]    compares its answers for every input with golden.txt
python3 -IB check.py PROGRAM keep|ftz --freeze [JOBS]   prints the lines of golden.txt from a program that asks the GPU

A line of golden.txt has the mode, the function, the SHA-256 of a GB10's answers for the 2^20 inputs of the sample, and the one for all 2^32 inputs:
of the 256 digests, as text, of 2^24 answers each. The words are little-endian, as on every host that the emulator supports."""
import hashlib, math, os, pathlib, struct, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
SAMPLE, INF, NAN = 4 << 20, math.inf, 0x7FFFFFFF
NAMES = "__sinf __cosf __tanf __sincosf_sin __sincosf_cos __expf __exp10f __logf __log2f __log10f __tanhf __powf".split()
# What the functions give at 0, -0, 1, -1, inf, -inf: from the definitions, but for the ones that a comment names. NaN is one word.
SPECIAL = {
    "__sinf": (0.0, -0.0, None, None, NAN, NAN), "__cosf": (1.0, 1.0, None, None, NAN, NAN), "__tanf": (0.0, -0.0, None, None, NAN, NAN),
    "__expf": (1.0, 1.0, None, None, INF, 0.0), "__exp10f": (1.0, 1.0, None, None, INF, 0.0),
    "__logf": (-INF, -INF, 0.0, NAN, INF, NAN), "__log2f": (-INF, -INF, 0.0, NAN, INF, NAN), "__log10f": (-INF, -INF, 0.0, NAN, INF, NAN),
    "__tanhf": (0.0, -0.0, None, None, 1.0, -1.0)}
SPECIAL["__sincosf_sin"], SPECIAL["__sincosf_cos"] = SPECIAL["__sinf"], SPECIAL["__cosf"]
WHERE = (0, 0x80000000, 0x3F800000, 0xBF800000, 0x7F800000, 0xFF800000)


def word(v): return v if isinstance(v, int) else struct.unpack("<I", struct.pack("<f", v))[0]
def place(x): return (x >> 23) * 9 + 4  # in the sample, of a power of two


def run(*args): return subprocess.run([str(a) for a in args], stdout=subprocess.PIPE, check=True, timeout=600).stdout


def sampled(program, what):
    out, at, found = run(program, what), 0, {}
    while at < len(out):
        end = out.index(b"\n", at)
        found[out[at:end].decode()] = out[end + 1:end + 1 + SAMPLE]
        at = end + 1 + SAMPLE
    return found


def part(program, f, n):
    """The digests of 16 times 2^24 answers."""
    digests = []
    with subprocess.Popen([program, "every", str(f), str(n)], stdout=subprocess.PIPE) as p:
        while block := p.stdout.read(4 << 24): digests.append(hashlib.sha256(block).hexdigest())
    if p.returncode or len(digests) != 16: sys.exit(f"{NAMES[f]}: part {n} failed")
    return digests


def every(program, jobs):
    with ThreadPoolExecutor(jobs) as pool: parts = list(pool.map(lambda k: part(program, k // 16, k % 16), range(16 * len(NAMES))))
    return {name: hashlib.sha256("".join(sum(parts[16 * f:16 * f + 16], [])).encode()).hexdigest() for f, name in enumerate(NAMES)}


def main():
    program, mode, *rest = sys.argv[1:]
    options = [a for a in rest if a.startswith("--")]
    jobs = int(next((a for a in rest if not a.startswith("--")), os.cpu_count()))
    lines = [line.split() for line in pathlib.Path(__file__).with_name("golden.txt").read_text().splitlines()]
    golden = {name: (a, b) for m, name, a, b in lines if m == mode}
    if options == ["--freeze"]:
        sample, full = sampled(program, "sample"), every(program, jobs)
        for name in NAMES: print(mode, name, hashlib.sha256(sample[name]).hexdigest(), full[name])
        return 0
    if set(golden) != set(NAMES): return print(f"golden.txt lacks functions for {mode}") or 1
    if options == ["--every"]:
        full = every(program, jobs)
        wrong = [f"{name}: not the answers of the GPU" for name in NAMES if full[name] != golden[name][1]]
        print(*wrong, f"{len(NAMES)} functions, 2^32 answers each, {len(wrong)} wrong", sep="\n")
        return bool(wrong)
    sample, wrong, special = sampled(program, "sample"), [], 0
    if list(sample) != NAMES: wrong.append(f"other functions: {list(sample)}")
    for name, words in sample.items():
        if hashlib.sha256(words).hexdigest() != golden[name][0]: wrong.append(f"{name}: not the answers of the GPU")
        for x, want in zip(WHERE, SPECIAL.get(name, ())):
            if want is None: continue
            is_ = struct.unpack_from("<I", words, 4 * place(x))[0]
            special += 1
            if is_ != word(want): wrong.append(f"{name}({x:08X}) is {is_:08X}, not {word(want):08X}")
    # The digests tell the C library's functions, which are nearer to the exact answer, from the GPU's.
    for name, words in sampled(program, "host").items():
        if hashlib.sha256(words).hexdigest() == golden[name][0]: wrong.append(f"{name}: the control has the digest too")
    print(*wrong, f"{len(sample)} functions: {len(sample) << 20:,} answers against the GPU's digests, {special} special values, {len(wrong)} wrong", sep="\n")
    return bool(wrong)


if __name__ == "__main__": sys.exit(main())
