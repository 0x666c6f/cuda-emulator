"""check.py BUILD_DIR [CONFIG], or check.py --prefix INSTALLED: the sizes of textures, and reads at their longest sides, on an emulator
that is installed, moved to another place, and used from there. README.md says what is compared."""
import argparse, array, hashlib, os, resource, shutil, subprocess as sp, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXTURE = ROOT / 'tests' / 'texture'
OLD_RULE, WORDS = 1, 2048  # a fault of limit_filter.cpp; the words of a line of reads
GB10_WORDS = 'f46a5556a2188e8469195692b357ea6e7b4f41675d9262f5ae57af82ef914329'  # of all words, as a GB10 wrote them with --words
FINE = ('1d', '1dlayered', '2dx', '2dpitchx', '2dmipmapx', '2dmipmapy', '3dz')  # those with more digits than the old rule had


def results(lines):
    """(what, SHAPE/SIZE[/way]): the answer, in the order of the lines."""
    return {tuple(line.split(' ')[1:3]): line.split(' ')[3] for line in lines}


def case_of(key):
    return '/'.join(key[1].split('/')[:2])


def run(program, words, *arguments):
    """The answers, the words of each line of reads, and the end of a program."""
    done = sp.run([str(program), *arguments, '--words', str(words)], capture_output=True, text=True, timeout=120)
    found, data = results(done.stdout.splitlines()), array.array('I')
    data.frombytes(words.read_bytes())
    reads = [key for key in found if key[0] == 'read']
    if len(data) != WORDS * len(reads):
        sys.exit(f'{words.name}: {len(data)} words for {len(reads)} lines of reads')
    return found, {key: data[WORDS * i:WORDS * (i + 1)] for i, key in enumerate(reads)}, done


def frozen(program, name):
    """The lines of a capture, whole, and those that a package gives otherwise."""
    golden = (FIXTURE / f'{name}.txt').read_text().splitlines()
    done = sp.run([str(program)], capture_output=True, text=True, timeout=120)
    lines = done.stdout.splitlines()
    faults = [f'{name}: {a} | on a GB10 {b}' for a, b in zip(lines, golden) if a != b]
    if done.returncode or len(lines) != len(golden):
        faults.append(f'{name}: {len(lines)} of {len(golden)} lines, end {done.returncode}: {done.stderr[-200:]}')
    return golden, faults


def one_limit(names):
    """How many of the textures that a GB10 takes one limit of 16,384 for every side refuses, and how many it takes that a GB10 refuses. `names` has
    the sides of each, and whether a GB10 takes it."""
    old = [(max(sides) <= 16384, taken) for sides, taken in names]
    return old.count((False, True)), old.count((True, False))


def unlike(a, b):
    return sum(x != y for x, y in zip(a, b))


def package(options, work):
    """An installed emulator away from where it was installed."""
    if options.prefix:
        return options.prefix.resolve()
    first, moved = work / 'first', work / 'moved' / 'package'
    config = ['--config', options.config] if options.config else []
    sp.run(['cmake', '--install', str(options.build.resolve()), '--prefix', str(first), *config], check=True, stdout=sp.DEVNULL)
    moved.parent.mkdir()
    shutil.move(first, moved)
    sp.run([sys.executable, '-IB', str(ROOT / 'tools' / 'check_core.py'), '--package', str(moved)], check=True, stdout=sp.DEVNULL)
    return moved


def build(prefix, work, config):
    out = work / 'build'
    cache = [f'-DCMAKE_CXX_COMPILER_LAUNCHER={os.environ["SCCACHE"]}'] if os.environ.get('SCCACHE') else []
    sp.run(['cmake', '-S', str(HERE / 'consumer'), '-B', str(out), f'-DCMAKE_BUILD_TYPE={config or "Release"}', f'-DCMAKE_PREFIX_PATH={prefix}',
            f'-DTEXTURE_FIXTURE={FIXTURE}', *cache], check=True, stdout=sp.DEVNULL)
    sp.run(['cmake', '--build', str(out), '--parallel', '2'], check=True, stdout=sp.DEVNULL)
    # Every header of the emulator is that of the package, and the reference has none.
    consumers = {name: out / f'{name}_consumer' for name in ('limit_filter', 'long_sides', 'side_limits')}
    for program in (*consumers.values(), out / 'limit_reference'):
        used = [Path(word).resolve() for file in (out / 'CMakeFiles' / f'{program.name}.dir').rglob('*.d') for word in file.read_text().replace('\\\n', ' ').split() if word.startswith('/')]
        of_tree, of_package = [p for p in used if ROOT / 'emu' in p.parents], [p for p in used if prefix.resolve() in p.parents]
        if not used or of_tree or bool(of_package) != (program.name != 'limit_reference'):
            sys.exit(f'{program.name} is not built as it should be: {len(used)} files, {len(of_tree)} of the source tree, {len(of_package)} of the package')
    return consumers, out / 'limit_reference'


def main():
    # One byte, not 0, keeps the kernel from starting the host's crash reporter if a program stops.
    resource.setrlimit(resource.RLIMIT_CORE, (1, 1) if resource.getrlimit(resource.RLIMIT_CORE)[1] else (0, 0))
    parser = argparse.ArgumentParser()
    parser.add_argument('build', nargs='?', type=Path)
    parser.add_argument('config', nargs='?', default='')
    parser.add_argument('--prefix', type=Path)
    options = parser.parse_args()
    if bool(options.build) == bool(options.prefix):
        parser.error('a build directory or --prefix')
    golden = results((FIXTURE / 'limit_filter.txt').read_text().splitlines())
    cases = list(dict.fromkeys(map(case_of, golden)))
    if len(golden) != 240 or len(cases) != 40:
        sys.exit('other cases than those of the capture')

    with tempfile.TemporaryDirectory(prefix='texture-limit-') as tmp:
        work = Path(tmp)
        consumers, reference = build(package(options, work), work, options.config)
        # The reference gives the words of the GB10: each line has its digest, and all of them together the hash of what the GB10 wrote.
        found, words, done = run(reference, work / 'reference')
        if done.returncode or found != golden or hashlib.sha256((work / 'reference').read_bytes()).hexdigest() != GB10_WORDS:
            sys.exit('the reference is not the capture of the GB10')
        old, old_words, _ = run(reference, work / 'old', str(OLD_RULE))
        lines = {key for key in golden if old[key] != golden[key]}
        if lines != {key for key in golden if key[0] == 'read' and key[1].split('/')[0] in FINE and '/unit/' in key[1]}:
            sys.exit('the old rule for digits changes other lines than it should')
        changed = {key: unlike(old_words[key], words[key]) for key in lines}
        if not all(changed.values()):
            sys.exit('the old rule for digits leaves the words of a line as they are')

        with ThreadPoolExecutor(4) as pool:
            runs = dict(zip(cases, pool.map(lambda case: run(consumers['limit_filter'], work / case.replace('/', '-'), '--case', case), cases)))
        faults, exact, answers, compared = [], 0, 0, 0
        for case, (got, got_words, done) in runs.items():
            want = {key: value for key, value in golden.items() if case_of(key) == case}
            bad = [f'{" ".join(key)}: {got.get(key)}, on a GB10 {want.get(key)}' for key in want.keys() | got.keys() if key[0] != 'read' and got.get(key) != want.get(key)]
            for key in want:
                if key[0] != 'read':
                    answers += 1
                    continue
                number = unlike(got_words[key], words[key]) if key in got_words else WORDS
                compared += WORDS
                if number or got.get(key) != want[key]:
                    old_too = key in got_words and got_words[key] == old_words[key]
                    bad.append(f'{key[1]}: {number} of {WORDS} words differ' + (', all as the old rule has them' if old_too else ''))
            if done.returncode:
                bad.append(f'{case} ended with {done.returncode}: {done.stderr[-200:]}')
            faults += bad
            exact += not bad
        # The older captures: 806 lines of limits, answers and reads without a filter, and the answers for 94 sizes.
        sides, more = frozen(consumers['long_sides'], 'long_sides')
        sizes, most = frozen(consumers['side_limits'], 'side_limits')
        faults += more + most
        for fault in sorted(faults)[:100]:
            print(fault)
        if faults:
            sys.exit(f'{len(faults)} faults')
        # The comparison notices one bit of one word, and an answer of another call.
        key = next(key for key in golden if key[0] == 'read')
        broken = array.array('I', words[key])
        broken[7] ^= 1
        if unlike(broken, runs[case_of(key)][1][key]) != 1:
            sys.exit('a wrong word went unnoticed')
        # One limit of 16,384 for every side, as the emulator had, must be wrong in what it refuses and in what it takes.
        refused = {case_of(key) for key, answer in golden.items() if key[0] != 'read' and answer != 'error-0'}
        at_limits = one_limit([([int(case.split('/')[1])], case not in refused) for case in cases])
        names = [line.split(' ')[1:] for line in sizes if ' linear/' not in line]
        of_sizes = one_limit([([int(side) for side in name.split('/')[1].split('x')], answer == 'bound') for name, answer in names])
        if at_limits != (27, 0) or of_sizes != (30, 8):
            sys.exit(f'one limit of 16,384 for every side goes unnoticed: {at_limits}, {of_sizes}')
        print(f'{exact} of {len(cases)} textures like the GB10 on a moved package: {answers} answers and {compared} words; {len(sides)} lines of long sides and {len(sizes)} sizes too')
        print(f'one limit of 16,384 refuses {at_limits[0]} of the {len(cases)}, and is wrong for {sum(of_sizes)} of the {len(sizes)} sizes: {of_sizes[0]} refused, {of_sizes[1]} taken')
        print(f'the old rule for digits changes {len(changed)} lines, {sum(changed.values())} of {WORDS * len(changed)} words')


if __name__ == '__main__':
    main()
