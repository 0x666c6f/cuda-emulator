"""python3 -IB check.py PROGRAM          compares the program's answers with rules.py and with golden.txt
python3 -IB check.py --freeze OUTPUT  prints golden.txt from the output of a run on the GPU

golden.txt has a SHA-256 for each function, of the answers a GB10 gave for 16,384 inputs."""
import hashlib, pathlib, struct, subprocess, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); import rules
COUNT, STEP = 16384, 5  # inputs behind a digest; every fifth of them also goes through the rules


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
    run = lambda *a: subprocess.run([sys.argv[1], *a, str(COUNT)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=60).stdout
    given = [(r[:4], r[4:7], r[7]) for r in struct.iter_unpack("<4I4Q", run("inputs"))]
    golden = dict(reversed(line.split()) for line in pathlib.Path(__file__).with_name("golden.txt").read_text().splitlines())
    seen, wrong = set(), []
    for name, words in answers(run("0")):
        seen.add(name); bits = 64 if name.startswith("__fma_") or "2double" in name or name[2] == "d" and "2float" not in name else 32
        for i in range(0, COUNT, STEP):
            is_, want = struct.unpack_from("<Q", words, 8 * i)[0], rules.answer(name, given[i])
            if (rules.value(is_, bits) if want == rules.NAN else is_) != want:
                wrong.append(f"{name} of input {i} is {is_:X}, by the rule {want if want == rules.NAN else format(want, 'X')}")
                break
        if hashlib.sha256(words).hexdigest() != golden.get(name): wrong.append(f"{name}: not the answers of the GPU")
    if seen != set(golden) or len(seen) != 138: wrong.append(f"not the same functions: {sorted(seen ^ set(golden))}")
    print(*wrong, f"{len(seen)} functions: {len(seen) * COUNT:,} answers against the GPU's digests, {len(seen) * len(range(0, COUNT, STEP)):,} against the rules, {len(wrong)} wrong", sep="\n")
    return bool(wrong)


if __name__ == "__main__": sys.exit(main())
