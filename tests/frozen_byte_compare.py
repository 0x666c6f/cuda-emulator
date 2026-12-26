#!/usr/bin/env python3
"""Compare two captured outputs with each other and with frozen expected bytes.

  frozen_byte_compare.py EXPECTED SHA256 RUN_A RUN_B
  frozen_byte_compare.py --self-test

SHA256 is the digest of EXPECTED. Write it as a literal in the calling test: a digest
recomputed at run time from either run, or from EXPECTED, proves nothing.
Exit status: 0 match, 1 mismatch, 2 invalid case.
"""
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import unittest

MATCH, MISMATCH, INVALID_CASE = 0, 1, 2


def difference(want, got):
    """None when equal, else a line with both lengths, the count and the first index."""
    if want == got:
        return None
    shared = min(len(want), len(got))
    at = [i for i in range(shared) if want[i] != got[i]]
    first = at[0] if at else shared
    show = lambda data: f"0x{data[first]:02x}" if first < len(data) else "absent"
    total = len(at) + max(len(want), len(got)) - shared
    return (f"{total} bytes differ, first at {first}: want {show(want)}, got {show(got)}; "
            f"lengths {len(want)} and {len(got)}")


def compare(expected, sha256, run_a, run_b):
    """Return (status, report lines)."""
    if not re.fullmatch("[0-9a-f]{64}", sha256):
        return INVALID_CASE, ["the pin is not a lowercase SHA-256"]
    if not expected:
        return INVALID_CASE, ["the expected bytes are empty"]
    actual = hashlib.sha256(expected).hexdigest()
    if actual != sha256:
        return INVALID_CASE, [f"the expected bytes have digest {actual}, not the pin {sha256}"]
    pairs = (("run A against expected", expected, run_a),
             ("run B against expected", expected, run_b),
             ("run B against run A", run_a, run_b))
    report = [f"{name}: {diff}" for name, want, got in pairs if (diff := difference(want, got))]
    if report and run_a == run_b:
        report.append("the runs agree with each other but not with the expected bytes")
    return (MISMATCH, report) if report else (MATCH, [f"{len(expected)} bytes match in both runs"])


def compare_files(expected, sha256, run_a, run_b):
    paths = expected, run_a, run_b
    try:
        for i, path in enumerate(paths):
            if any(os.path.samefile(path, other) for other in paths[:i]):
                return INVALID_CASE, [f"{path} is given twice; each input needs its own file"]
        data = []
        for path in paths:
            with open(path, "rb") as f:
                data.append(f.read())
    except OSError as error:
        return INVALID_CASE, [str(error)]
    return compare(data[0], sha256, data[1], data[2])


class SelfTest(unittest.TestCase):
    # A published SHA-256 example (FIPS 180), so neither value comes from this file's code.
    WANT = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
    PIN = "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"

    def check(self, status, a, b, *lines):
        got, report = compare(self.WANT, self.PIN, a, b)
        self.assertEqual(got, status, report)
        for line in lines:
            self.assertIn(line, report)

    def test_match(self):
        self.check(MATCH, self.WANT, self.WANT, "56 bytes match in both runs")

    def test_faults_in_one_run_or_both(self):
        w = self.WANT
        faults = {
            "one bit, first byte": (bytes([w[0] ^ 1]) + w[1:], "1 bytes differ, first at 0: want 0x61, got 0x60; lengths 56 and 56"),
            "one bit, last byte": (w[:-1] + bytes([w[-1] ^ 0x80]), "1 bytes differ, first at 55: want 0x71, got 0xf1; lengths 56 and 56"),
            "words reordered": (w[4:8] + w[:4] + w[8:], "8 bytes differ, first at 0: want 0x61, got 0x62; lengths 56 and 56"),
            "last byte lost": (w[:-1], "1 bytes differ, first at 55: want 0x71, got absent; lengths 56 and 55"),
            "first byte lost": (w[1:], None),
            "empty": (b"", "56 bytes differ, first at 0: want 0x61, got absent; lengths 56 and 0"),
            "byte added": (w + b"\0", "1 bytes differ, first at 56: want absent, got 0x00; lengths 56 and 57"),
            "all bytes reversed": (w[::-1], None),
        }
        for name, (bad, text) in faults.items():
            with self.subTest(name):
                a, b = (["run A against expected: " + text], ["run B against expected: " + text]) if text else ([], [])
                self.check(MISMATCH, bad, w, *a)
                self.check(MISMATCH, w, bad, *b)
                self.check(MISMATCH, bad, bad, *a, *b, "the runs agree with each other but not with the expected bytes")

    def test_runs_wrong_in_different_places(self):
        status, report = compare(self.WANT, self.PIN, b"x" + self.WANT[1:], self.WANT[:-1] + b"x")
        self.assertEqual((status, len(report)), (MISMATCH, 3))
        self.assertTrue(report[2].startswith("run B against run A: 2 bytes differ, first at 0"))

    def test_expected_bytes_must_have_the_pinned_digest(self):
        wrong = self.WANT[4:8] + self.WANT[:4] + self.WANT[8:]
        # Expected file and both runs carry the same wrong bytes; only the pin can tell.
        self.assertEqual(compare(wrong, self.PIN, wrong, wrong)[0], INVALID_CASE)
        self.assertEqual(compare(self.WANT[:-1], self.PIN, self.WANT, self.WANT)[0], INVALID_CASE)
        self.assertEqual(compare(b"", hashlib.sha256(b"").hexdigest(), b"", b"")[0], INVALID_CASE)
        for pin in ("", self.PIN[:-1], self.PIN.upper(), self.PIN + "\n"):
            self.assertEqual(compare(self.WANT, pin, self.WANT, self.WANT)[0], INVALID_CASE)

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as folder:
            path = lambda name: os.path.join(folder, name)
            for name, data in (("want", self.WANT), ("a", self.WANT), ("b", self.WANT),
                               ("bad_a", self.WANT[:-1]), ("bad_b", self.WANT[:-1])):
                with open(path(name), "wb") as f:
                    f.write(data)
            os.symlink(path("want"), path("alias"))
            for status, names in ((MATCH, ("want", "a", "b")), (MISMATCH, ("want", "bad_a", "bad_b")),
                                  (INVALID_CASE, ("bad_a", "a", "b")), (INVALID_CASE, ("want", "a", "missing")),
                                  (INVALID_CASE, ("want", "a", "a")), (INVALID_CASE, ("want", "alias", "b")),
                                  (INVALID_CASE, ("want", "a"))):
                with self.subTest(names):
                    args = [path(names[0]), self.PIN, *map(path, names[1:])]
                    run = subprocess.run([sys.executable, __file__, *args], capture_output=True, text=True)
                    self.assertEqual(run.returncode, status, run.stdout + run.stderr)
                    self.assertEqual(run.stdout.startswith("MATCH: "), status == MATCH)


def main():
    if sys.argv[1:] == ["--self-test"]:
        unittest.main(argv=sys.argv[:1])
    if len(sys.argv) != 5:
        print(__doc__, file=sys.stderr)
        return INVALID_CASE
    status, report = compare_files(*sys.argv[1:])
    print(("MATCH", "MISMATCH", "INVALID_CASE")[status] + ": " + "\n  ".join(report))
    return status


if __name__ == "__main__":
    sys.exit(main())
