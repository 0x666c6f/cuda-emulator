"""check.py REPLAY: tex3DGrad with derivatives along the depth alone and the nearest level returns the words of a GB10 in gb10.txt, through every half between two levels. Derivatives along
the width, no limits, a level or 1/256 of a level less or more, and a blend of two levels do not."""
import subprocess, sys
from pathlib import Path

READS = 2048
SIDES, LIMITS = ('8x4x64', '64x16x8', '5x33x19'), ('0-99', '0.7-2.6', '1.5-1.5', '0.5-2.5', '0.496094-2.49609')
NAMES = [f'{sides}/{limits}' for sides in SIDES for limits in LIMITS]
# How many words change in each line. Where both limits are 1.5, it is always level 2.
FAULTS = {
    'width': [1455, 1024, 0, 1024, 1024, 1874, 1024, 0, 1024, 850, 1452, 749, 0, 749, 750],
    'open': [0, 1280, 1792, 1280, 942, 0, 1280, 1792, 1280, 942, 0, 1280, 1792, 1280, 942],
    'less': [1455, 511, 0, 511, 513, 1455, 511, 0, 511, 513, 1281, 511, 0, 511, 513],
    'more': [1537, 513, 0, 513, 513, 1537, 513, 0, 513, 513, 1280, 513, 0, 513, 513],
    'under': [5, 1, 0, 1, 2, 5, 1, 0, 1, 2, 4, 1, 0, 1, 2],
    'over': [7, 3, 0, 3, 3, 7, 3, 0, 3, 3, 5, 3, 0, 3, 3],
    'linear': [1530, 2046, 2048, 2046, 2046, 1530, 2046, 2048, 2046, 2046, 1275, 2046, 2048, 2046, 2046],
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
