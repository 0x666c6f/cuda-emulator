"""check.py REPLAY: the lines of ../texture/views.cu are those of a GB10 in ../texture/views.txt. A read without a filter at a level of 0.5, 1.5 or 2.5 is one from the level after it: that level in its
place gives the same words, and the level before does not."""
import re, subprocess, sys
from pathlib import Path

KINDS = {'1dmip': 58, '2dmip': 58, '3dmip': 58, '2dlayeredmip': 67, 'cubemip': 52, 'cubelayeredmip': 60}  # lines with reads at a half and no filter
LEVELS = {'1dmip': 4, '2dmip': 4, '3dmip': 4, '2dlayeredmip': 3, 'cubemip': 3, 'cubelayeredmip': 3}
ONE_LEVEL = 57  # of them, views with one level: there is no other to take
READS = 238052, [48008, 43480, 8190]  # reads at a half, and those that differ from the level before, at 0.5, 1.5 and 2.5


def one_level(kind, view):
    """Whether the view has one level. A level that the array does not have is its last one."""
    levels = re.fullmatch(r'levels(\d+|-1)-(\d+|-1)', view)
    if not levels:
        return False
    first, last = (LEVELS[kind] - 1 if int(n) < 0 else min(int(n), LEVELS[kind] - 1) for n in levels.groups())
    return first == last


def main():
    golden = (Path(__file__).resolve().parents[1] / 'texture' / 'views.txt').read_text().split()
    done = subprocess.run([sys.argv[1]], capture_output=True, text=True, timeout=100)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    lines = [line.split(' ') for line in done.stdout.splitlines()]
    if [line[0] for line in lines] != [str(n) for n in range(len(golden))]:
        sys.exit(f'{len(lines)} lines, and {len(golden)} of a GB10')
    halves = [line for line in lines if len(line) == 11]  # number, kind, view, level before, level after, reads, three counts, the view given back, digest
    wrong = [line for line, taken in zip(lines, golden) if '-'.join(line[9:] if len(line) == 11 else line[3:]) != taken]
    for line in wrong[:20]:
        print('unlike the GB10:', ' '.join(line))
    if wrong:
        sys.exit(f'{len(wrong)} of {len(golden)} lines differ')
    kinds = {kind: sum(line[1] == kind for line in halves) for kind in KINDS}
    if kinds != KINDS or len(halves) != sum(KINDS.values()):
        sys.exit(f'the lines are not those that were checked: {kinds}')
    alone = 0
    for number, kind, view, before, after, _, *shows, _, digest in halves:
        if after != digest:
            sys.exit(f'not the level after the half: line {number}, {kind} {view}')
        alone += one_level(kind, view)
        if (before == digest) != one_level(kind, view) or any(map(int, shows)) == one_level(kind, view):
            sys.exit(f'the level before the half goes unnoticed: line {number}, {kind} {view}')
    reads = sum(int(line[5]) for line in halves), [sum(int(line[n]) for line in halves) for n in (6, 7, 8)]
    if (alone, reads) != (ONE_LEVEL, READS):
        sys.exit(f'the reads are not those that were checked: {alone}, {reads}')
    print(f'{len(golden)} lines like the GB10. {len(halves)} have reads at a half without a filter: the level after it gives the same in all, the level before changes the {len(halves) - alone} with '
          f'more levels than one, in {sum(reads[1])} reads')


if __name__ == '__main__':
    main()
