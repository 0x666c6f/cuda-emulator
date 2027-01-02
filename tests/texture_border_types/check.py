"""check.py REPLAY: reads outside a plane with a border color give the bytes of a GB10 in gb10.txt in each of the 29 types of tex2D. A color of 0, and types of 8 and 16 bits with the
nearest number or the high bits of the word, do not."""
import subprocess, sys
from pathlib import Path

LINES = 72
SIZES = [1, 1, 1, 2, 4, 1, 1, 2, 4, 2, 2, 4, 8, 2, 2, 4, 8, 4, 4, 8, 16, 4, 4, 8, 16, 4, 4, 8, 16]  # of the types, in the order of TYPES in ../texture/fetch.cuh
NARROW = 17  # the first of them have elements of 8 and 16 bits
FAULTS = {'zero': (70, 29), 'nearest': (64, NARROW), 'high': (70, NARROW)}  # how many lines change, and how many types show it


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=50)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    lines = [line.split(' ') for line in done.stdout.splitlines()]
    if len(lines) != LINES or any(len(line) != 6 or len(line[5]) != 2 * sum(SIZES) for line in lines):
        sys.exit(f'{len(lines)} lines in place of {LINES}, or lines that are not whole')
    return lines


def types(line):
    at = 0
    for size in SIZES:
        yield line[5][2 * at:2 * (at + size)]
        at += size


def main():
    golden, exact = [line.split(' ') for line in (Path(__file__).parent / 'gb10.txt').read_text().splitlines()], run(sys.argv[1])
    wrong = [' '.join(line[:4]) for line, of_gb10 in zip(exact, golden, strict=True) if line != of_gb10]
    if wrong:
        sys.exit(f'{len(wrong)} of {LINES} lines are unlike the GB10: ' + '; '.join(wrong[:8]))
    print(f'{LINES} lines, each with 48 reads outside and 16 inside into {len(SIZES)} types, like the GB10')
    for fault, (count, shown) in FAULTS.items():
        other = run(sys.argv[1], fault)
        changed = sum(a[4:] != b[4:] for a, b in zip(golden, other, strict=True))
        of = {i for a, b in zip(golden, other) for i, (x, y) in enumerate(zip(types(a), types(b))) if x != y}
        if changed != count or of != set(range(shown)):
            sys.exit(f'{fault}: {changed} lines change, in the types {sorted(of)}')
        print(f'{fault}: {changed} lines change, in {shown} types')


if __name__ == '__main__':
    main()
