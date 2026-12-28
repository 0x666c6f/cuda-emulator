"""Checks that the core stands alone, and that it is still what SOURCE_MAP.tsv says it came from.

    python3 tools/check_core.py [--package PREFIX]

With --package: that the installed package has the core's headers and licenses, and nothing of an adapter."""
import argparse, csv, hashlib, re, sys
from pathlib import Path

SYSTEM = set('float.h functional link.h math.h memory setjmp.h stddef.h stdint.h stdio.h stdlib.h string.h type_traits ucontext.h utility vector'.split())
OWN = {'emu/api.h', 'emu/api.cpp', 'emu/fdiv_rn.h', 'emu/fsub_rn.h', 'emu/launch_ex.h', 'emu/mma_exact.h', 'emu/mma_gb10.h', 'emu/mma_s8.h', 'emu/shared_races.cpp', 'emu/shared_races.h', 'emu/tensor_inputs.h', 'emu/tensor_sum.h'}  # written here, not extracted
LICENSES = {'LICENSE', 'NOTICE', 'BSD-3-Clause-CUTLASS.txt'}


def includes(root):
    """Every include of the core ends in the core or in the C and C++ libraries."""
    emu, wrong = root / 'emu', []
    for f in sorted(p for p in emu.rglob('*') if p.is_file()):
        for line in re.findall(r'^\s*#\s*include\s+(.+?)\s*(?:/[/*].*)?$', f.read_text(), re.M):
            name = line[1:-1]
            places = [emu, emu / 'include'] + ([f.parent] if line[0] == '"' else [])
            inside = any((p / name).is_file() and (p / name).resolve().is_relative_to(emu.resolve()) for p in places)
            if not (inside or line[0] == '<' and name in SYSTEM):
                wrong.append(f'{f.relative_to(root)} includes {line}, which is not of the core')
    cmake = '\n'.join(l.split('#')[0] for l in (root / 'CMakeLists.txt').read_text().splitlines())
    for word in ('adapters', 'FetchContent', 'ExternalProject', 'find_package', 'find_library', 'add_subdirectory'):
        if word in cmake:
            wrong.append(f'CMakeLists.txt names {word}: the core builds from its own files alone')
    return wrong


def provenance(root):
    wrong, known = [], set(OWN)
    for name in sorted(OWN):
        if not (root / name).is_file():
            wrong.append(f'{name} is missing from the core')
    with open(root / 'SOURCE_MAP.tsv', newline='') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    for r in rows:
        if r['status'] == 'consumer':
            continue
        for name in r['standalone_path'].split(','):
            known.add(name)
            if not (root / name).is_file():
                wrong.append(f'{name} is in SOURCE_MAP.tsv and not here')
            elif r['status'] == 'unchanged':
                b = (root / name).read_bytes()
                if hashlib.sha256(b).hexdigest() != r['upstream_sha256'] or hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest() != r['upstream_blob_sha1']:
                    wrong.append(f'{name} is not the upstream file any more')
    for f in sorted(p for p in (root / 'emu').rglob('*') if p.is_file()):
        if str(f.relative_to(root)) not in known:
            wrong.append(f'{f.relative_to(root)} has no source in SOURCE_MAP.tsv')
    if not {'LICENSE', 'NOTICE'} <= {r['standalone_path'] for r in rows if r['status'] == 'unchanged'}:
        wrong.append('SOURCE_MAP.tsv does not hold LICENSE and NOTICE to the upstream files')
    if 'Redistribution and use in source and binary forms' not in text(root / 'LICENSES/BSD-3-Clause-CUTLASS.txt'):
        wrong.append('the terms of the CUTLASS attribution are missing')
    commit = text(root / 'adapters/sparkplug/source.commit').strip()
    if not re.fullmatch('[0-9a-f]{40}', commit) or commit not in text(root / 'README.md'):
        wrong.append('the README does not name the commit in adapters/sparkplug/source.commit')
    return wrong


def package(root, prefix):
    want = {f'include/sparkplug-cuda-emulator/{f.relative_to(root / "emu")}': f for f in (root / 'emu').rglob('*.h')}
    want.update({f'share/licenses/sparkplug-cuda-emulator/{n}': root / ('LICENSES' if n.startswith('BSD') else '') / n for n in LICENSES})
    have = {str(f.relative_to(prefix)): f for f in prefix.rglob('*') if f.is_file()}
    wrong = [f'the package lacks {n}' for n in sorted(want.keys() - have.keys())]
    wrong += [f'the package has another {n}' for n in sorted(want.keys() & have.keys()) if want[n].read_bytes() != have[n].read_bytes()]
    built = re.compile(r'lib[^/]*(/[^/]+)?/(libsparkplug_cuda_(sim|emulator_races)\.a|cmake/sparkplug_cuda_emulator/sparkplug_cuda_emulator-[a-z-]+\.cmake)')
    return wrong + [f'the package has {n}, which is not of the core' for n in sorted(have.keys() - want.keys()) if not built.fullmatch(n)]


def text(p):
    return p.read_text() if p.is_file() else ''


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent)
    a.add_argument('--package', type=Path)
    a = a.parse_args(argv)
    wrong = includes(a.root) + provenance(a.root) + (package(a.root, a.package) if a.package else [])
    print('\n'.join(wrong) or 'the core stands alone and matches its sources')
    return 1 if wrong else 0


if __name__ == '__main__':
    sys.exit(main())
