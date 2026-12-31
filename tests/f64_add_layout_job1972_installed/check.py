"""Replay only the two digest-pinned native layouts observed on GB10."""
from hashlib import sha256
import json
from pathlib import Path
import resource
import signal
import subprocess
import sys

gold, output = (Path(arg).resolve() for arg in sys.argv[1:])
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
profiles = {
    "volatile": (gold, "59c41715b44d5e4bdf3a01b72116ddf231d7867f980deb6409cdb05f07df3646"),
    "direct": (gold.with_name("direct-words.tsv"), "90497a1d765d35e59740737ae4c8bef681fce5c007d138823d396876b2da7a31"),
}
reference, resolved, guard_inputs = {}, {}, []
exe = output / "replay"
domain = None

def mixed_nan_add(op, width, left, right):
    inf, magnitude, quiet = 0x7FF0000000000000, 0x7FFFFFFFFFFFFFFF, 1 << 51
    return (op == "add" and width == 64 and
            (left & magnitude) > inf and (right & magnitude) > inf and
            (left | quiet) != (right | quiet))

for profile, (words, digest) in profiles.items():
    if sha256(words.read_bytes()).hexdigest() != digest:
        raise SystemExit(f"Unverified native layout data: {profile}")
    gold_rows = [
        (op, int(width), int(left, 16), int(right, 16), int(bits, 16))
        for op, width, left, right, bits in map(str.split, words.read_text().splitlines())
    ]
    reference[profile] = [row[4] for row in gold_rows]
    keys = [row[:4] for row in gold_rows]
    if domain is None:
        domain = keys
    elif keys != domain:
        raise SystemExit("Layout input domains differ")
    args = [exe, words] + (["--direct-profile"] if profile == "direct" else [])
    actual = subprocess.check_output(args, text=True, timeout=30).splitlines()
    if len(actual) != 2304 or len(gold_rows) != 2304:
        raise SystemExit("Unexpected replay size")
    resolved[profile] = []
    for (op, width, left, right, expected), line in zip(gold_rows, actual, strict=True):
        model_bits, lowered_bits = line.split()
        if mixed_nan_add(op, width, left, right):
            if lowered_bits != "guard":
                raise SystemExit("Unscoped production translation accepted a conflicting addition")
            if profile == "volatile":
                guard_inputs.append((left, right))
            bits = int(model_bits, 16)
        else:
            bits = int(lowered_bits, 16)
        if bits != expected or int(model_bits, 16) != expected:
            raise SystemExit(f"Exact word mismatch in {profile} for {op} f{width} {left:x}/{right:x}")
        resolved[profile].append(bits)

for left, right in guard_inputs:
    run = subprocess.run([exe, "--guard", f"{left:x}", f"{right:x}"],
                         capture_output=True, text=True, timeout=5)
    if run.returncode != -signal.SIGABRT or "cuda_emu: add.rn.f64: ambiguous NaN payloads" not in run.stderr:
        raise SystemExit(f"Production guard changed for {left:x}/{right:x}")
assert len(guard_inputs) == 30
cross_layout = sum(x != y for x, y in zip(resolved["volatile"], resolved["direct"], strict=True))
assert cross_layout == len(guard_inputs)

def differences(actual, expected):
    return sum(a != b for a, b in zip(actual, expected, strict=True))

canonical = [
    0x7FF8000000000000 if key[1] == 64 and (word & 0x7FFFFFFFFFFFFFFF) > 0x7FF0000000000000 else word
    for key, word in zip(domain, resolved["volatile"], strict=True)
]
finite = resolved["volatile"].copy()
finite[domain.index(("add", 32, 0x3F800000, 0x3F800000))] ^= 1
controls = {
    "wrong_native_layout": differences(resolved["direct"], reference["volatile"]),
    "blanket_fp64_canonicalization": differences(canonical, reference["volatile"]),
    "finite_bit_flip": differences(finite, reference["volatile"]),
}
assert controls == {"wrong_native_layout": 30, "blanket_fp64_canonicalization": 430, "finite_bit_flip": 1}
mapping = json.loads((output / "lowering.json").read_text())
assert not mapping["refused"]
assert mapping["lowered"] == {f"{op}.rn.f{width}": 1 for op in ("add", "div") for width in (32, 64)}
code = (output / "replay.ii").read_text()
assert "plain_add(T a, T b) { return a + b; }" in code
assert "plain_divide(T a, T b) { return a / b; }" in code
print(json.dumps({
    "exact_words_by_proven_layout": {key: len(rows) for key, rows in resolved.items()},
    "runtime_translated_words_per_layout": 2304 - len(guard_inputs),
    "production_guard_rejections": len(guard_inputs),
    "planted_fault_differences": controls,
}, indent=2))
