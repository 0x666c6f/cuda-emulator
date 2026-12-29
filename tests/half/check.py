"""python3 -IB check.py PROGRAM half|bf16     compares the program's answers with rules.py, and with golden_half.txt or golden_bf16.txt if it is there
python3 -IB check.py --freeze OUTPUT       prints that file from the output of a run on the GPU

They are to have a SHA-256 for each function, of the answers a GB10 gives for 65,536 inputs."""
import hashlib, pathlib, struct, subprocess, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); import rules
COUNT, FUNCTIONS = 65536, 173  # inputs behind a digest
SPECIAL = {s | w + d for s in (0, 0x8000) for w in (0, 0x80, 0x400, 0x3C00, 0x3F80, 0x7C00, 0x7F80, 0x7FFE) for d in (-1, 0, 1) if w + d >= 0}  # as the first operand
RULES = sorted({*range(0, COUNT, 13), *SPECIAL})  # these go through the rules too


def answers(out):
    at = 0
    while at < len(out):
        end = out.index(b"\n", at)
        yield out[at:end].decode(), out[end + 1:end + 1 + 8 * COUNT]
        at = end + 1 + 8 * COUNT


def main():
    if sys.argv[1] == "--freeze":
        for name, words in answers(pathlib.Path(sys.argv[2]).read_bytes()): print(hashlib.sha256(words).hexdigest(), name)
        return 0
    if sys.argv[2] == "bf16": rules.bf16()
    run = lambda *a: subprocess.run([sys.argv[1], *a, str(COUNT)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=60).stdout
    given = [(r[:8], r[8:10], r[10], r[11]) for r in struct.iter_unpack("<8H2I2Q", run("inputs"))]
    file = pathlib.Path(__file__).with_name(f"golden_{sys.argv[2]}.txt")
    golden = dict(reversed(line.split()) for line in file.read_text().splitlines()) if file.exists() else None  # not there yet
    seen, wrong = set(), []
    for name, words in answers(run("0")):
        seen.add(name)
        for i in RULES:
            is_, want = struct.unpack_from("<Q", words, 8 * i)[0], rules.answer(name, given[i])
            if is_ != want:
                wrong.append(f"{name} of input {i} is {is_:X}, by the rule {want:X}")
                break
        if golden is not None and hashlib.sha256(words).hexdigest() != golden.get(name): wrong.append(f"{name}: not the answers of the GPU")
    if golden is not None and seen != set(golden) or len(seen) != FUNCTIONS: wrong.append(f"not the same functions: {sorted(seen ^ set(golden or ()))}")
    print(*wrong, f"{len(seen)} functions: {len(seen) * COUNT if golden else 0:,} answers against the GPU's digests, {len(seen) * len(RULES):,} against the rules, {len(wrong)} wrong", sep="\n")
    return bool(wrong)


if __name__ == "__main__": sys.exit(main())
