"""check.py PROGRAM [aniso|copies|aniso_blend and so on]: every case gives what a GB10 gave. golden.txt has a digest or an error for each case of capture.cu, and
the other files the outcome of each line of the program of their name; those of long_sides.txt and side_limits.txt are whole."""
import re, subprocess, sys
from pathlib import Path


def differing(lines, golden, named=0):
    """The cases whose digest or error is not that of the GB10. The outcome comes after the number and as many names."""
    got = []
    for number, line in enumerate(lines):
        words = line.split(' ')
        if words[0] != str(number):
            sys.exit(f'case {number} is missing: {line}')
        if named:
            got.append('-'.join(words[1 + named:]))
        else:
            got.append('error-' + words[-1] if words[-2] == 'error' else words[-1])
    if len(got) != len(golden):
        sys.exit(f'{len(got)} cases, and {len(golden)} of a GB10')
    return {n for n, (a, b) in enumerate(zip(got, golden)) if a != b}


# The values of maxAnisotropy that aniso.cu tries, and which of them read alike: CUDA cuts a value to the first of its class.
VALUES = [*range(18), 24, 32, 1000, 2**31 - 1, 2**31, 2**32 - 1]
SAMPLES = [0, 2, 4, 6, 8, 10, 12, 16]  # the largest number of samples, for derivatives
STEPS = [0, 2, 4, 8]  # the step between levels, with a linear filter
OFFSETS = [0, 2, 8]  # the same with a point filter and a bias, where only its rounding shows


# Copies of the layers of a 1D array whose kind does not say on which side the memory is. A GB10 asks the pointer, the emulator the kind.
OTHER_KIND = {f'1dlayered/2/{way}' for way in ('host-in/kind-other', 'host-out/kind-other', 'device-in/kind-default', 'device-in/kind-other',
                                               'device-out/kind-default', 'device-out/kind-other')}


def limit(value, classes=SAMPLES):
    return max(c for c in classes if c <= value)


def several(group):
    """Whether a read takes several samples. Derivatives in a volume or in layers of lines give a level only, and
    linear memory gives 0."""
    return group.startswith('gradients/') and not re.match('gradients/(grad3d|grad1dlayered|grad1dlinear)', group)


def served(group):
    """Reads with several samples that the emulator has: in planes and on cubes, with normalized coordinates."""
    return re.match('gradients/grad2d(layered)?(flat)?/|gradients/grad2dpitch/|gradients/gradcube', group)


def weights(text):
    return {int(c): int(w) for c, w in (part.split(':') for part in text.split(','))}


def pattern_fault(length, value, found):
    """What is wrong with the weights, in 1/16384, of a footprint of length x 1 texels. An even number of samples, one texel apart around the
    middle, has 1/ratio each, within 1.5%, and the outer two the rest. The ratio is at most the class of the value."""
    ratio, columns = min(length, max(limit(value), 1)), sorted(found)
    if ratio == 1:
        return None if found == {0: 16384} else 'more than one sample'
    half = len(columns) // 2
    if columns != list(range(-half, half)):
        return 'samples that are not side by side around the middle'
    if any(found[c] != found[-1 - c] for c in columns) or sum(found.values()) != 16384:
        return 'weights that are not even'
    if 2 * half != ratio + ratio % 2 and not (2 * half == ratio + 2 and found[-half] <= 32):  # two more samples with next to nothing
        return f'{2 * half} samples for a ratio of {ratio}'
    if any(abs(found[c] * ratio / 16384 - 1) > 0.015 for c in columns[1:-1]):
        return 'an inner weight that is not 1/ratio'
    return None


def clamping_faults(names, golden):
    """Whether the outcomes of a GB10 are those of a value that is cut to a largest one: none is refused, the object gives the value back,
    each class of values reads alike, and one class unlike the next."""
    groups, faults = {}, []
    for name, outcome in zip(names, golden):
        group, value = name.split(' ')
        groups.setdefault(group, []).append((int(value), outcome))
    for group, lines in groups.items():
        kind = group.split('/')
        if [v for v, _ in lines] != VALUES:
            sys.exit(f'{group}: other values than expected')
        if kind[0] == 'weights':
            for value, outcome in lines:
                # One sample with a linear filter, on the edge between two texels, has half of each: as two samples have.
                least = value if kind[1] == 'point' else max(value, 2)
                fault = pattern_fault(max(int(kind[2]), 1 if kind[1] == 'point' else 2), least, weights(outcome))
                if fault:
                    faults.append(f'{group} {value}: {fault}')
            reads = lines
            classes = SAMPLES if kind[1] == 'point' and int(kind[2]) >= 16 else None  # a shorter footprint does not reach the last classes
        else:
            for value, outcome in lines:
                if not re.fullmatch(f'taken-{value}-[0-9a-f]{{16}}', outcome):
                    faults.append(f'{group} {value}: {outcome}')
            reads = [(v, o.split('-')[-1]) for v, o in lines]
            steep = 'plain' not in kind and 'nan' not in kind
            classes = [0]
            if several(group):
                classes = SAMPLES
            elif kind[0] != 'taken' and steep:
                classes = STEPS if kind[3] == 'linear' else OFFSETS if kind[-2] != '0' else [0]
        for (v, a), (w, b) in zip(reads, reads[1:]):
            if classes is None:
                if limit(v) == limit(w) and a != b:
                    faults.append(f'{group}: {v} and {w} differ')
            elif (limit(v, classes) == limit(w, classes)) != (a == b):
                faults.append(f'{group}: {v} and {w} {"are alike" if a == b else "differ"}')
    return faults


def check_clamping(names, golden):
    faults = clamping_faults(names, golden)
    if faults:
        sys.exit('\n'.join(faults[:20]))
    # The check notices a GB10 that refuses the values over 16, that goes on over 16, or that takes them for no anisotropy.
    line = {name: n for n, name in enumerate(names)}
    group = 'gradients/grad2d/linear/linear/0/0-9'
    at = [line[f'{group} {v}'] for v in VALUES if v > 16]
    for wrong in ('error-1', 'taken-{}-0123456789abcdef', 'taken-{}-' + golden[line[f'{group} 1']].split('-')[-1]):
        other = list(golden)
        for n in at:
            other[n] = wrong.format(names[n].split(' ')[1])
        if not clamping_faults(names, other):
            sys.exit(f'{wrong} for the values over 16 went unnoticed')
    other = list(golden)
    n = line['weights/point/5 16']
    other[n] = golden[line['weights/point/7 16']]
    if len(clamping_faults(names, other)) < 2:
        sys.exit('the weights of another footprint went unnoticed')


def one_limit(line):
    """What one limit of 16,384 for every side, as the emulator once had, makes of a line of side_limits.txt."""
    name = line.split(' ')[1].split('/')
    return 'refused' if name[0] != 'linear' and max(int(side) for side in name[1].split('x')) > 16384 else 'bound'


def whole_lines(kind, lines):
    golden = (Path(__file__).parent / f'{kind}.txt').read_text().splitlines()
    if len(lines) != len(golden):
        sys.exit(f'{len(lines)} lines, and {len(golden)} of a GB10')
    wrong = [n for n, (a, b) in enumerate(zip(lines, golden)) if a != b]
    for n in wrong[:20]:
        print('unlike the GB10:', lines[n], '| it gave:', golden[n])
    if wrong:
        sys.exit(f'{len(wrong)} of {len(golden)} lines differ')
    if kind == 'side_limits':
        # One limit for all sides is noticed both ways: where it refuses what a GB10 takes, and takes what a GB10 refuses.
        ways = [('bound' if line.endswith(' bound') else 'refused', one_limit(line)) for line in golden]
        too_strict, too_lax = ways.count(('bound', 'refused')), ways.count(('refused', 'bound'))
        if not too_strict or not too_lax:
            sys.exit('one limit of 16,384 went unnoticed')
        print(f'one limit of 16,384 would refuse {too_strict} textures that a GB10 takes, and take {too_lax} that it refuses')
    print(f'{len(golden)} lines like the GB10')


def main():
    kind = sys.argv[2] if len(sys.argv) > 2 else ''
    named = {'': 0, 'aniso': 2, 'long_sides': None, 'side_limits': None}.get(kind, 1)
    golden = (Path(__file__).parent / (f'{kind}.txt' if kind else 'golden.txt')).read_text().split()
    run = subprocess.run([sys.argv[1]], capture_output=True, text=True, timeout=300)
    if run.returncode:
        sys.exit(f'the program ended with {run.returncode}: {(run.stdout + run.stderr)[-500:]}')
    lines = run.stdout.splitlines()
    if named is None:
        return whole_lines(kind, lines)
    wrong = differing(lines, golden, named)
    # The comparison notices one changed digit.
    broken = list(golden)
    broken[-7] = broken[-7][:-1] + ('0' if broken[-7][-1] != '0' else '1')
    if differing(lines, broken, named) != wrong ^ {len(golden) - 7}:
        sys.exit('a wrong digest went unnoticed')
    rejected = set()
    if kind == 'aniso':
        names = [' '.join(line.split(' ')[1:3]) for line in lines]
        check_clamping(names, golden)
        # What the emulator does not have, and stops at with its name: exactly the reads with several samples.
        rejected = {n for n, line in enumerate(lines) if line.endswith(' rejected')}
        many = {n for n, name in enumerate(names) if several(name) and not served(name) and int(name.split(' ')[1]) > 1}
        for n in sorted(rejected ^ many)[:20]:
            print('rejected without need:' if n in rejected else 'not rejected:', lines[n])
        if rejected != many:
            sys.exit(f'{len(rejected ^ many)} cases are wrongly rejected or accepted')
        wrong -= rejected
    elif kind.startswith('aniso_'):
        # tex1DGrad is not there: exactly the lines of the 1D shapes are left out.
        rejected = {n for n, line in enumerate(lines) if line.endswith(' left_out')}
        if rejected != {n for n, line in enumerate(lines) if '/1d' in line.split(' ')[1]}:
            sys.exit('other lines than those of tex1DGrad are left out')
        wrong -= rejected
    elif kind == 'copies':
        wrong -= {n for n, line in enumerate(lines) if line.split(' ')[1] in OTHER_KIND}
    for n in sorted(wrong)[:20]:
        print('unlike the GB10:', lines[n])
    if wrong:
        sys.exit(f'{len(wrong)} of {len(golden)} cases differ')
    if kind == 'copies':
        print(f'{len(OTHER_KIND)} more are not compared: see README.md')
    print(f'{len(golden) - len(rejected) - len(OTHER_KIND) * (kind == "copies")} cases like the GB10' + (f', and {len(rejected)} rejected or left out' if rejected else ''))


if __name__ == '__main__':
    main()
