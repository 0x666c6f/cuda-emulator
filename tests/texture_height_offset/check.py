"""check.py REPLAY: tex.level.3d without a filter between texels and with an offset of -8 to -3 along the height returns the words of a GB10 in gb10.txt, for every address mode. No offset, a shorter
or the opposite one, one along another side or in the coordinate, clamp for all modes, and another level do not."""
import subprocess, sys
from pathlib import Path

READS = 48
NAMES = [f'{sides}/{mode}/{level}' for sides in ('16x8x12', '9x17x11') for mode in ('wrap', 'mirror', 'border', 'clamp') for level in ('0.375', '1.625', 'nearest-1')]
# How many words change in each line. In the nearest level an offset and a place that moves as far are the same.
FAULTS = {
    'none': [40, 32, 32, 48, 40, 34, 48, 48, 48, 36, 24, 36, 48, 40, 40, 48, 48, 45, 48, 48, 48, 42, 36, 42],
    'shorter': [48, 40, 40, 48, 44, 42, 36, 24, 24, 24, 0, 12, 48, 48, 48, 48, 48, 45, 42, 36, 36, 36, 24, 30],
    'opposite': [40, 32, 32, 46, 36, 38, 30, 4, 4, 48, 48, 48, 48, 40, 40, 47, 46, 47, 48, 30, 29, 48, 48, 48],
    'width': [48, 48, 48, 48, 40, 40, 48, 48, 48, 48, 48, 48, 48, 40, 40, 48, 48, 48, 48, 48, 48, 48, 48, 48],
    'depth': [48, 48, 48, 48, 47, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 48, 47, 48, 48, 48, 48, 48, 48],
    'coordinate': [40, 32, 0, 44, 32, 0, 12, 0, 0, 8, 0, 0, 48, 40, 0, 47, 44, 0, 32, 12, 0, 30, 8, 0],
    'clamp': [44, 40, 36, 42, 44, 40, 46, 48, 46, 0, 0, 0, 33, 44, 32, 27, 42, 27, 33, 46, 33, 0, 0, 0],
    'less': [48, 48, 48, 48, 48, 48, 12, 12, 12, 48, 48, 48, 48, 48, 48, 48, 48, 48, 32, 30, 32, 48, 48, 48],
    'more': [48, 48, 48, 48, 48, 48, 12, 0, 2, 48, 48, 48, 48, 48, 48, 48, 48, 48, 32, 12, 15, 48, 48, 48],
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
