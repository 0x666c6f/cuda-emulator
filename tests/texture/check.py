"""check.py PROGRAM: the reads of every case give the words that a GB10 gave (golden.txt has a digest of each case).

The last 64 cases go where the emulator is known to miss a GB10 now and then, by a last place. Those of them that differ are named in
KNOWN: one more, or one less, fails too."""
import subprocess, sys
from pathlib import Path

GAP = 2192  # the first case of the known gaps
KNOWN = {*range(2192, 2201), *range(2202, 2225), 2253}


def differing(lines, golden):
    """The cases whose digest or error is not that of the GB10."""
    got = []
    for number, line in enumerate(lines):
        words = line.split(' ')
        if words[0] != str(number):
            sys.exit(f'case {number} is missing: {line}')
        got.append('error-' + words[-1] if words[-2] == 'error' else words[-1])
    if len(got) != len(golden):
        sys.exit(f'{len(got)} cases, and {len(golden)} of a GB10')
    return {n for n, (a, b) in enumerate(zip(got, golden)) if a != b}


def main():
    golden = (Path(__file__).parent / 'golden.txt').read_text().split()
    run = subprocess.run([sys.argv[1]], capture_output=True, text=True, timeout=300)
    if run.returncode:
        sys.exit(f'the program ended with {run.returncode}: {(run.stdout + run.stderr)[-500:]}')
    lines = run.stdout.splitlines()
    wrong = differing(lines, golden)
    # The comparison notices one changed digit.
    broken = list(golden)
    broken[7] = broken[7][:-1] + ('0' if broken[7][-1] != '0' else '1')
    if differing(lines, broken) != wrong ^ {7}:
        sys.exit('a wrong digest went unnoticed')
    for n in sorted(wrong ^ KNOWN)[:20]:
        print('unlike the GB10:' if n in wrong else 'now like the GB10, take it out of KNOWN:', lines[n])
    if wrong != KNOWN:
        sys.exit(1)
    print(f'{GAP} cases like the GB10, and {len(golden) - GAP - len(KNOWN)} of the {len(golden) - GAP} in the known gaps')


if __name__ == '__main__':
    main()
