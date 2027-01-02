"""check.py REPLAY: tex3DGrad with derivatives along the depth alone returns the words of a GB10 in gb10.txt, up to both limits of the level. Derivatives along the width, no limits, and
a level less or more do not."""
import subprocess, sys
from pathlib import Path

READS = 256
SIDES, LIMITS = ('8x4x64', '64x16x8', '5x33x19'), ('0-99', '0.7-2.6', '1.3-1.3', '-3-1.6', '2.4-99')
NAMES = [f'{sides}/{limits}' for sides in SIDES for limits in LIMITS]
# How many words change in each line. Where both limits are 1.3, that is always the level.
FAULTS = {
    'width': [143, 78, 0, 72, 105, 143, 78, 0, 72, 105, 111, 61, 0, 56, 73],
    'open': [0, 226, 256, 169, 101, 0, 226, 256, 121, 149, 0, 226, 256, 141, 128],
    'less': [111, 46, 0, 40, 73, 111, 46, 0, 40, 73, 95, 46, 0, 41, 57],
    'more': [111, 46, 0, 40, 73, 111, 46, 0, 40, 73, 95, 46, 0, 41, 57],
}


def words(text):
    lines = {}
    for line in text.splitlines():
        name, *runs = line.split(' ')
        lines[name] = [word for run in runs for word, _, n in [run.partition('*')] for _ in range(int(n or 1))]
    if list(lines) != NAMES or any(len(line) != READS for line in lines.values()):
        sys.exit(f'{len(lines)} lines in place of {len(NAMES)}, or lines that are not whole')
    return lines


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=50)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    return words(done.stdout)


def main():
    golden, exact = words((Path(__file__).parent / 'gb10.txt').read_text()), run(sys.argv[1])
    wrong = [(name, i) for name in NAMES for i in range(READS) if exact[name][i] != golden[name][i]]
    for name, i in wrong[:20]:
        print(f'unlike the GB10: {name}, read {i}: {exact[name][i]}, not {golden[name][i]}')
    if wrong:
        sys.exit(f'{len(wrong)} of {len(NAMES) * READS} words differ')
    print(f'{len(NAMES) * READS} words like the GB10')
    for fault, expected in FAULTS.items():
        other = run(sys.argv[1], fault)
        counts = [sum(a != b for a, b in zip(golden[name], other[name], strict=True)) for name in NAMES]
        if counts != expected:
            sys.exit(f'{fault}: not the words that were checked change: {counts}')
        print(f'{fault}: {sum(counts)} words change, in {sum(n > 0 for n in counts)} lines')


if __name__ == '__main__':
    main()
