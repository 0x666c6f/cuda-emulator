"""check.py REPLAY: several samples on cubemaps give the digests of a GB10 in ../texture/aniso_mixed_cube.txt, and the opposite face, one sample, smaller derivatives and other edges do not."""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LINES = 640
CHANGED = {'face': 214, 'one': 190, 'half': 188, 'seam': 111}  # of each third line, which are 214


def run(*command):
    done = subprocess.run(command, capture_output=True, text=True, timeout=200)
    if done.returncode:
        sys.exit(f'{command[1:]} ended with {done.returncode}: {(done.stdout + done.stderr)[-300:]}')
    lines = [line.split(' ') for line in done.stdout.splitlines()]
    if [line[0] for line in lines] != [str(n) for n in range(LINES)] or any(len(line) != 3 for line in lines):
        sys.exit(f'{command[1:]} gave {len(lines)} lines, or lines that are not whole')
    return lines


def main():
    golden = (Path(__file__).resolve().parent.parent / 'texture' / 'aniso_mixed_cube.txt').read_text().splitlines()
    if len(golden) != LINES:
        sys.exit('aniso_mixed_cube.txt is not whole')
    with ThreadPoolExecutor(3) as pool:
        exact, *others = pool.map(lambda words: run(sys.argv[1], *words), [[], *([control] for control in CHANGED)])
    wrong = [' '.join(line[:2]) for line, digest in zip(exact, golden) if line[2] != digest]
    if wrong:
        sys.exit(f'{len(wrong)} of {LINES} lines are unlike the GB10: ' + '; '.join(wrong[:8]))
    third = exact[::3]
    for (control, due), lines in zip(CHANGED.items(), others):
        changed = [line for line, other in zip(third, lines[::3]) if line[2] != other[2]]
        if len(changed) != due:
            sys.exit(f'{control} changes {len(changed)} lines, and not {due}')
        # The edges count with a filter between texels alone; other samples show with more than two texels a side.
        shown = {line[0] for line in changed}
        for number, name, _ in third:
            side, texels = int(name.split('/')[2]), name.split('/')[5]
            if (number in shown) != (texels == 'linear') if control == 'seam' else number not in shown and (control == 'face' or side > 2):
                sys.exit(f'{control} does not show where it must: line {number}, {name}')
    print(f'{LINES} lines like the GB10. Of each third line there change ' + ', '.join(f'{n} with {control}' for control, n in CHANGED.items()))


if __name__ == '__main__':
    main()
