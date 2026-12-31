"""check.py REPLAY: tex3DLod without a filter between texels, past the edge on one side of a volume alone, returns the words of a GB10 in gb10.txt for every side and address mode. The address
mode or the place on another side, clamp for all modes, and another level do not."""
import subprocess, sys
from pathlib import Path

READS = 32
NAMES = [f'{sides}/{side}/{mode}/{level}' for sides in ('16x8x12', '9x17x11') for side in ('width', 'height', 'depth')
         for mode in ('wrap', 'mirror', 'border', 'clamp') for level in ('0.375', '1.625', 'nearest-1')]
# How many words change in each line. Past a border all words are its color, at every level.
FAULTS = {
    'axis': [32] * 72,
    'place': [32] * 72,
    'clamp': [32, 32, 32, 12, 12, 6, 32, 32, 32, 0, 0, 0, 32, 28, 32, 12, 12, 6, 32, 32, 32, 0, 0, 0, 32, 32, 32, 12, 12, 6, 32, 32, 32, 0, 0, 0]
    + [32, 28, 32, 13, 12, 6, 32, 32, 32, 0, 0, 0, 32, 32, 32, 12, 12, 6, 32, 32, 32, 0, 0, 0, 32, 29, 32, 13, 14, 5, 32, 32, 32, 0, 0, 0],
    'less': [32, 32, 32, 32, 32, 32, 0, 0, 0, 32, 32, 32] * 6,
    'more': [32, 32, 32, 32, 32, 32, 0, 0, 0, 32, 32, 32] * 6,
}


def words(text):
    lines = {line.split()[0]: line.split()[1:] for line in text.splitlines()}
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
