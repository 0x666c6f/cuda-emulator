"""check.py REPLAY: filtered reads of long textures and of their smaller levels have the digests of a GB10 in ../texture/long_filter.txt, and four faults do not."""
import collections, subprocess, sys
from pathlib import Path

LINES = 1472
SMALLER = {'1dlevel1': 40, '3dlevel1y': 8, '3dlevel1z': 20, '3dlevel2z': 40, '3dlevel3z': 40, '3dlevel4z': 20}  # reads of smaller levels alone, by the level
# How many lines each fault changes. The first one changes only what has smaller levels, and the other three each need a mode that the line has.
FAULTS = {'coarse': 102, 'point': 1043, 'clamp': 877, 'less': 278}


def run(program, *fault):
    done = subprocess.run([program, *fault], capture_output=True, text=True, timeout=150)
    if done.returncode:
        sys.exit(f'the program ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    lines = [line.split(' ') for line in done.stdout.splitlines()]
    if len(lines) != LINES or any(len(line) != 3 or line[0] != str(i) for i, line in enumerate(lines)):
        sys.exit(f'{len(lines)} lines in place of {LINES}, or lines that are not whole')
    return lines


def main():
    golden = (Path(__file__).parents[1] / 'texture' / 'long_filter.txt').read_text().split()
    exact = run(sys.argv[1])
    wrong = [line for line, digest in zip(exact, golden, strict=True) if line[2] != digest]
    for number, name, _ in wrong[:20]:
        print(f'unlike the GB10: line {number}, {name}')
    if wrong:
        sys.exit(f'{len(wrong)} of {LINES} lines differ')
    names = [line[1].split('/') for line in exact]
    smaller = collections.Counter(name[0] for name in names if 'level' in name[0])
    if smaller != SMALLER:
        sys.exit(f'the lines are not those that were checked: {dict(smaller)}')
    print(f'{LINES} lines of 1,024 reads like the GB10, {sum(smaller.values())} of them of smaller levels alone')
    for fault, count in FAULTS.items():
        changed = [name for name, line, other in zip(names, exact, run(sys.argv[1], fault), strict=True) if line[2] != other[2]]
        if len(changed) != count:
            sys.exit(f'{fault}: {len(changed)} lines change in place of {count}')
        odd = [name for name in changed if fault in ('coarse', 'less') and 'level' not in name[0] and 'mipmap' not in name[0] or fault == 'clamp' and name[3] == 'clamp']
        if odd:
            sys.exit(f'{fault}: also changes {"/".join(odd[0])}')
        print(f'{fault}: {count} lines change')


if __name__ == '__main__':
    main()
