"""check.py REPLAY: tex3DLod around the corners of a volume, where eight texels in each of two levels are blended, returns the words of a GB10 in gb10.txt for every address mode. Other texels,
another level, one level, no filter and another address mode do not."""
import subprocess, sys
from pathlib import Path

READS = 64
MODES = ('wrap', 'mirror', 'border', 'clamp', 'wrap-mirror-border', 'border-wrap-clamp')
NAMES = [f'{sides}/{mode}/{level}' for sides in ('16x8x12', '9x17x11') for mode in MODES for level in ('0.375', '0.5', '1.625')]
# How many words change in each line. At a corner mirror gives the texel at the edge twice, so that clamp changes only the reads that go farther.
FAULTS = {
    'inside': [64] * 36,
    'less': [64, 64, 64, 64, 64, 64, 63, 63, 63, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 63, 63, 63, 64, 64, 64, 64, 64, 64, 64, 64, 64],
    'more': [64] * 36,
    'nearest': [64, 64, 64, 64, 64, 64, 63, 63, 63, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 63, 63, 63, 64, 64, 64, 64, 64, 64, 64, 64, 64],
    'point': [64, 64, 64, 28, 28, 28, 63, 63, 63, 23, 23, 23, 64, 64, 64, 64, 64, 64, 64, 64, 64, 31, 31, 34, 63, 63, 63, 26, 26, 27, 64, 64, 64, 64, 64, 64],
    'clamp': [64, 64, 64, 15, 15, 17, 64, 64, 64, 0, 0, 0, 64, 64, 64, 64, 64, 64, 64, 64, 64, 20, 19, 19, 64, 64, 64, 0, 0, 0, 64, 64, 64, 64, 64, 64],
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
