# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import subprocess
import sys

binary, mode, evidence = sys.argv[1:]
capture = Path(__file__).with_name("captures")
output = Path(evidence)
sentinel = 2**64 - 1
initial_values = (sentinel, sentinel - 1)


def expected_rows(repeat):
    expected = {}
    for surface in ("host", "device"):
        name = f"{mode}-{surface}-{repeat}.tsv"
        for job in ("job559", "job692", "job704"):
            for row in (capture / job / name).read_text().splitlines()[1:]:
                numbers = tuple(map(int, row.split()))
                if job == "job559":
                    selector, status, value = numbers
                    starts = initial_values
                else:
                    selector, initial, status, value = numbers
                    starts = (initial,)
                for initial in starts:
                    key = (surface, selector, initial)
                    if expected.setdefault(key, (status, value)) != (status, value):
                        raise SystemExit(f"conflicting captures for {key}")
    for selector in (7, 8, 9, 11):
        for initial in initial_values:
            expected["host", selector, initial] = (1, initial)
    return expected


def run(label, *args):
    trace = subprocess.check_output([binary, *args], text=True, timeout=10)
    (output / f"{mode}-{label}.txt").write_text(trace)
    result = {}
    for row in trace.splitlines():
        surface, selector, initial, status, value = row.split()
        key = (surface, int(selector), int(initial))
        if key in result:
            raise SystemExit(f"duplicate observation: {key}")
        result[key] = (int(status), int(value))
    return result


nominal = run("nominal")
fault = run("fault", "--swap-refusal-output-policy")
for repeat in (1, 2, 3):
    expected = expected_rows(repeat)
    if nominal != expected or fault.keys() != expected.keys():
        raise SystemExit(f"{mode} repeat {repeat}: installed result or observation keys differ")
    changed = {key: value for key, value in fault.items() if expected[key] != value}
    if changed != {
        ("host", 3, sentinel - 1): (215, sentinel),
        ("device", 3, sentinel - 1): (215, sentinel - 1),
    }:
        raise SystemExit(f"{mode} repeat {repeat}: wrong differences in fault control: {changed}")
print(f"{mode}: 32 retained selector/sentinel checks, 8 CPU-only host rows; 2 faults caught")
