"""python3 -IB results.py OUT ANSWERS      whether each case gave a result, and one that depends on the input. ANSWERS is the output of check or device."""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); import capture
out = pathlib.Path(sys.argv[1]); want = json.loads((out / "capture.json").read_text()); got = capture.read(want, pathlib.Path(sys.argv[2]).read_bytes()); N = want["threads"]
ONE = ("unsigned __activemask()",)                              # the same for all threads, as it should be
bad = []; few = []
for c in want["cases"]:
    what = c["declaration"]; n = [len(set(got[c["number"]][k * N:(k + 1) * N])) for k in range(len(c["columns"]))]
    if any(v == 1 for v in n) and what not in ONE: bad.append(f"{what}: always the same result, {n}")
    elif n and n[0] <= 40: few.append(f"{what}: {n}")
print(f"{len(got)} cases, {N} threads: {sum(bool(c['columns']) for c in want['cases'])} with a result, {len(bad)} wrong"); print("at most 40 values:", len(few), "of them", sum(f.split("(")[0].split()[0] == "bool" for f in few), "are bool;", "; ".join(f for f in few if not f.startswith("bool"))[:6000])
if bad: sys.exit("\n".join(bad[:40]))
