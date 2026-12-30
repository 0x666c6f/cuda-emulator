"""check.py REPLAY: tex3DLod at the corners of a volume without a filter between texels, from two levels or the nearest one, returns the words of a GB10 in gb10.txt for every address mode.
Another corner, another texel, another level, a filter and another address mode do not."""
import subprocess, sys
from pathlib import Path

READS = 64
MODES = ('wrap', 'mirror', 'border', 'clamp', 'wrap-mirror-border', 'border-wrap-clamp')
NAMES = [f'{sides}/{mode}/{level}' for sides in ('16x8x12', '9x17x11') for mode in MODES for level in ('0.375', '0.5', '1.625', 'nearest-1')]
# How many words change in each line, for the first volume and the second. A read of the border has the same word at each corner and level.
FAULTS = {
    'corner': [56, 56, 56, 56, 64, 64, 64, 64, 10, 10, 10, 10, 64, 64, 64, 64, 8, 8, 8, 8, 16, 16, 16, 16]
    + [56, 56, 56, 56, 64, 64, 64, 64, 10, 10, 10, 10, 64, 64, 64, 64, 8, 8, 8, 8, 16, 16, 16, 16],
    'inside': [64, 64, 64, 64, 64, 64, 64, 15, 64, 64, 64, 64, 59, 59, 59, 15, 64, 64, 64, 64, 64, 64, 64, 64]
    + [64, 64, 64, 64, 64, 64, 64, 15, 64, 64, 64, 64, 60, 60, 60, 15, 64, 64, 64, 64, 64, 64, 64, 64],
    'less': [64, 64, 64, 64, 64, 64, 64, 64, 9, 9, 9, 9, 64, 64, 64, 64, 12, 12, 12, 12, 12, 12, 12, 12]
    + [64, 64, 64, 64, 64, 64, 64, 64, 9, 9, 9, 9, 64, 64, 64, 64, 12, 12, 12, 12, 12, 12, 12, 12],
    'more': [64, 64, 64, 64, 64, 64, 64, 64, 9, 9, 9, 9, 64, 64, 64, 64, 12, 12, 12, 12, 12, 12, 12, 12]
    + [64, 64, 64, 64, 64, 64, 64, 64, 9, 9, 9, 9, 64, 64, 64, 64, 12, 12, 12, 12, 12, 12, 12, 12],
    'linear': [64, 64, 64, 64, 50, 50, 50, 20, 37, 37, 39, 39, 4, 4, 4, 0, 51, 51, 51, 51, 53, 53, 53, 53]
    + [64, 64, 64, 64, 51, 51, 51, 20, 37, 37, 39, 39, 5, 5, 5, 0, 51, 51, 51, 51, 53, 53, 53, 53],
    'clamp': [55, 55, 55, 55, 20, 20, 20, 0, 55, 55, 55, 55, 0, 0, 0, 0, 54, 54, 54, 54, 54, 54, 54, 54]
    + [55, 55, 55, 55, 24, 24, 25, 0, 55, 55, 55, 55, 0, 0, 0, 0, 54, 54, 54, 54, 54, 54, 54, 54],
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
