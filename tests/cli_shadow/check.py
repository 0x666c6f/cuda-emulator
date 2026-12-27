"""Read the synthetic two-block CPU capture from stdin. No route or parity claim."""

import io
import json
import re
import sys

# Fixed independently of the producer. Position is the zero-based ordinal.
# Each pair gives the expected block and four bytes in capture order.
EXPECTED = ((0, bytes.fromhex("2124272a")), (1, bytes.fromhex("3134373a")))


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def mismatch(stream):
    """Return the first difference, or None for an exact synthetic match."""
    for index, (block, expected) in enumerate(EXPECTED):
        where = f"row {index}"
        line = stream.readline(1025)
        if not line:
            return f"{where} missing"
        if len(line) > 1024:
            return f"{where} too long"
        try:
            row = json.loads(line.decode("utf-8"), object_pairs_hook=unique_object)
        except (ValueError, RecursionError):
            return f"{where} invalid JSON"
        if not isinstance(row, dict) or row.keys() != {"origin", "ordinal", "block", "bytes_hex"}:
            return f"{where} fields"
        if row["origin"] != "synthetic":
            return f"{where} origin"
        for key, want in (("ordinal", index), ("block", block)):
            if type(row[key]) is not int or row[key] != want:
                return f"{where} {key}"
        text = row["bytes_hex"]
        if not isinstance(text, str) or not re.fullmatch("[0-9a-f]{8}", text):
            return f"{where} bytes_hex"
        for offset, (got, want) in enumerate(zip(bytes.fromhex(text), expected)):
            if got != want:
                return f"{where} byte {offset} expected {want:02x} got {got:02x}"
    if stream.read(1):
        return f"row {len(EXPECTED)} extra"
    return None


def self_check():
    # Handwritten JSONL, never generated from EXPECTED or a producer run.
    first = b'{"origin":"synthetic","ordinal":0,"block":0,"bytes_hex":"2124272a"}\n'
    last = b'{"origin":"synthetic","ordinal":1,"block":1,"bytes_hex":"3134373a"}\n'
    clean = first + last
    cases = (
        ("clean", clean, None),
        ("missing", first, "row 1 missing"),
        ("extra", clean + last, "row 2 extra"),
        ("swapped", last + first, "row 0 ordinal"),
        ("wrong block", clean.replace(b'"block":1', b'"block":0'), "row 1 block"),
        ("last byte", clean.replace(b"3134373a", b"3134373b"), "row 1 byte 3 expected 3a got 3b"),
        ("false origin", first + last.replace(b"synthetic", b"observed"), "row 1 origin"),
        ("duplicate", first.replace(b'{', b'{"origin":"device",') + last, "row 0 invalid JSON"),
        ("boolean", clean.replace(b'"ordinal":0', b'"ordinal":false'), "row 0 ordinal"),
        ("short bytes", clean.replace(b"3134373a", b"313437"), "row 1 bytes_hex"),
    )
    for name, data, want in cases:
        got = mismatch(io.BytesIO(data))
        if got != want:
            sys.exit(f"{name} expected {want!r}, got {got!r}")
        print(f"{name} -> {got or 'synthetic match'}")
    print(f"{len(cases)} handcrafted cases passed")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-check"]:
        self_check()
    elif sys.argv[1:]:
        sys.exit("usage: check.py [--self-check] (default reads JSONL from stdin)")
    else:
        error = mismatch(sys.stdin.buffer)
        if error:
            sys.exit(error)
        print("synthetic match")
