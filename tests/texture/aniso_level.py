"""aniso_level.py PROGRAM [samples|diagonal|leaning|blend|blend_diagonal|between|between_diagonal|edges|edges_diagonal|cube]: the levels, the samples, or the blend of gradient reads with several samples are those of a GB10. aniso_level.txt
has a digest for each line of aniso_level.cu, and aniso_samples.txt, aniso_diagonal.txt and aniso_leaning.txt for each of aniso_samples.cu, and aniso_blend.txt, aniso_between.txt, aniso_edges.txt and those of _diagonal for each of aniso_blend.cu, and aniso_cube.txt for aniso_cube.cu. A replay with a fault must be noticed: a wrong level, a
wrong place, a wrong weight, a wrong blend. Faults in the blend must leave the places and weights as they are."""
import subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# The lines, the reads of each, and the faults with the least number of lines that each must change.
LEVEL = ('aniso_level.txt', 308, 768, [
    ('the next level', 308), ('the level before', 308), ('the level of a read with one sample', 200), ('no limit', 200),
    ('limits that are not cut to sixteenths', 1), ('an area without the rounding of the unit', 1), ('a width over the length', 1),
    ('several samples over an edge of a cube', 1)])
PLACES = [
    ('samples half a texel off', 170), ('samples along the other axis', 170), ('the same weight for each', 100), ('weights split to the last bit', 1),
    ('a count that is the ratio rounded up', 1), ('two samples always one texel apart', 1), ('two samples that do not look at the direction', 1)]
ANGLES = PLACES + [
    ('samples along the mirrored direction', 170), ('samples one texel apart on the longer axis', 170), ('a direction with all its digits', 1),
    ('never the direction of a sum', 1)]
# The faults with the part of the lines that each must change. Of the 10 formats, 4 are floating point and two are sRGB. Bits under the last one
# are only cut where a sample has several texels: with a linear filter, in half of the lines.
BLENDS = [
    ('each sample rounded, then their mean', .99), ('a tie down', .9), ('samples added one at a time', .05), ('all samples added at once', .1),
    ('sRGB samples added two at a time', .01), ('texels cut under the largest of all samples', .2), ('three bits kept under the last one', .2),
    ('sRGB codes blended as they are', .2), ('sRGB with digits under 2^-22', .05)]
BETWEEN = BLENDS + [
    ('the next level before the first', .3), ('samples of both levels in turns', .2), ('each level rounded, then their mean', .99),
    ('the texels of the other level', .99), ('sRGB samples added across levels', .005)]
EDGES = BETWEEN + [('mirror for border, and border for mirror', .99)]
# The numbers of the faults in aniso_cube.cpp, which has no address modes or orders of levels, with the least number of lines. Half of the 960 lines
# have a filter between levels. The last four move samples or change weights.
CUBE = [
    (1, BLENDS[0][0], 950), (2, BLENDS[1][0], 860), (3, BLENDS[2][0], 48), (4, BLENDS[3][0], 96), (5, BLENDS[4][0], 10), (6, BLENDS[5][0], 192), (7, BLENDS[6][0], 150),
    (8, BLENDS[7][0], 180), (9, BLENDS[8][0], 48), (12, 'each level rounded, then their mean', 470), (13, 'the texels of the other level', 950), (14, 'sRGB samples added across levels', 3),
    (16, 'the texels of the opposite face', 950), (17, 'a row of samples over two faces', 950), (18, 'no more than one row of the next face', 150),
    (19, 'the weight of a missing corner is lost', 200), (20, 'the end of a side has its full weight in a corner', 100)]
MOVING = {17, 18, 19, 20}
SETS = {
    'cube': ('aniso_cube.txt', 960, 512, CUBE),
    'edges': ('aniso_edges.txt', 480, 512, [(fault, int(480 * part)) for fault, part in EDGES]),
    'edges_diagonal': ('aniso_edges_diagonal.txt', 480, 512, [(fault, int(480 * part)) for fault, part in EDGES]),
    'blend': ('aniso_blend.txt', 1200, 512, [(fault, int(1200 * part)) for fault, part in BLENDS]),
    'blend_diagonal': ('aniso_blend_diagonal.txt', 800, 512, [(fault, int(800 * part)) for fault, part in BLENDS]),
    'between': ('aniso_between.txt', 600, 512, [(fault, int(600 * part)) for fault, part in BETWEEN]),
    'between_diagonal': ('aniso_between_diagonal.txt', 400, 512, [(fault, int(400 * part)) for fault, part in BETWEEN]),
    'samples': ('aniso_samples.txt', 264, 512, PLACES),
    'diagonal': ('aniso_diagonal.txt', 176, 512, ANGLES),
    'leaning': ('aniso_leaning.txt', 176, 512, ANGLES + [('lengths compared with all their digits', 1)])}


def replay(program, fault=0):
    run = subprocess.run([program, str(fault)], capture_output=True, text=True, timeout=120)
    if run.returncode:
        sys.exit(f'the program ended with {run.returncode}: {run.stderr[-500:]}')
    return [line.split(' ') for line in run.stdout.splitlines()]


def main():
    name, count, reads, faults = SETS[sys.argv[2]] if len(sys.argv) > 2 else LEVEL
    golden = (Path(__file__).parent / name).read_text().split()
    lines = replay(sys.argv[1])
    if [int(line[0]) for line in lines] != list(range(len(golden))) or len(golden) != count:
        sys.exit(f'{len(lines)} lines, and {len(golden)} of a GB10')
    wrong = [line for line, digest in zip(lines, golden) if line[2] != digest]
    for line in wrong[:20]:
        print('unlike the GB10:', *line)
    if wrong:
        sys.exit(f'{len(wrong)} of {len(golden)} lines differ')
    with ThreadPoolExecutor(4) as pool:
        numbered = [fault if len(fault) == 3 else (number, *fault) for number, fault in enumerate(faults, 1)]
        replays = list(pool.map(lambda fault: replay(sys.argv[1], fault[0]), numbered))
    for (number, fault, least), other in zip(numbered, replays):
        changed = sum(line[2] != digest for line, digest in zip(other, golden))
        if (faults is not CUBE or number not in MOVING) and [line[3:] for line in other] != [line[3:] for line in lines]:
            sys.exit(f'{fault}: this also moves a sample or changes a weight')
        print(f'{fault}: {changed} lines differ')
        if changed < least:
            sys.exit('that is too few')
    print(f'{len(golden)} lines like the GB10, {len(golden) * reads} reads')


if __name__ == '__main__':
    main()
