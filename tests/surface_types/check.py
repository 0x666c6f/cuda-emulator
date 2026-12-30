"""Replay the CUDA 13.5 surface signature matrix against the installed package."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess as sp
import tempfile

HERE = Path(__file__).resolve().parent
GEOMETRIES = [('1D',1), ('2D',2), ('3D',3), ('1DLayered',2), ('2DLayered',3),
              ('Cubemap',3), ('CubemapLayered',3)]
FORMS = ('read_pointer', 'read_value', 'write')
BAD = ['bool', 'double', 'int3', 'UserPixel']
HEADER = 'surface_indirect_functions.h'
CHANGED = 'surfCubemapLayeredwrite'


def require(ok, msg):
    if not ok:
        raise SystemExit(msg)


def rows(types):
    for i, t in enumerate(types):
        for kind, dims in GEOMETRIES:
            for form in FORMS:
                name = 'surf' + kind + ('write' if form == 'write' else 'read')
                leading = {'read_pointer':[t+'*'], 'read_value':[], 'write':[t]}[form]
                args = leading + ['cudaSurfaceObject_t'] + ['int'] * dims + ['cudaSurfaceBoundaryMode']
                result = t if form == 'read_value' else 'void'
                yield dict(id=f'p{i:02d}_{kind}_{form}', payload=t, name=name, form=form, dims=dims,
                           result=result, args=', '.join(args))


def calls(row, exact, negative=False):
    key, name, form = row['id'], row['name'], row['form']
    prefix = {'read_pointer':['p'], 'read_value':[], 'write':['*p']}[form]
    arguments = ', '.join(prefix + ['s'] + list('xyz'[:row['dims']]))
    callee = name + ('<T>' if form == 'read_value' else '')
    assign = '*p = ' if form == 'read_value' else ''
    lines = [f'#line 1 "{key}"', '{']
    if exact:
        # A pointer target checks exact argument types even if an ordinary call allows conversions.
        lines.extend([f'using F = {row["result"]} (*)({row["args"]});',
                      f'static_assert(std::is_same_v<decltype(static_cast<F>(&{name}<T>)), F>);',
                      f'static_assert(!noexcept({callee}({arguments}, cudaBoundaryModeClamp)));',
                      f'static_assert(std::is_same_v<decltype({callee}({arguments})), {row["result"]}>);'])
    lines.append(f'{assign}{callee}({arguments}, cudaBoundaryModeClamp);')
    if not negative:
        lines.append(f'{assign}{callee}({arguments});')
    return '\n'.join(lines+['}'])


def source(batch, exact=True, negative=False):
    result = ['#include "probe.h"']
    for i,t in enumerate(dict.fromkeys(r['payload'] for r in batch)):
        result.append(f'__global__ void check{i}(cudaSurfaceObject_t s, int x, int y, int z, {t}* p) {{')
        result.append('using T = '+t+';')
        result.extend(calls(r,exact,negative) for r in batch if r['payload']==t)
        result.append('}')
    return '\n'.join(result)+'\n'


def compile_code(work, label, src, fail=False):
    (work / 'consumer' / 'generated.cpp').write_text(src)
    run = sp.run(['cmake', '--build', str(work / 'build')],
                 capture_output=True, text=True, timeout=120,
                 env=dict(os.environ, LC_ALL='C'))
    log = run.stdout + run.stderr
    if fail:
        require(run.returncode > 0, f'{label}: expected compiler rejection')
        require('fatal error' not in log and 'internal compiler error' not in log, log)
    else:
        require(run.returncode == 0, f'{label}: {log[:4000]}')
    return log


def reject_batch(work, batch, label):
    # Value reads have unconstrained return declarations. Only real calls force their bodies.
    log = compile_code(work, label, source(batch, False, True), fail=True)
    errors = [line for line in log.splitlines() if 'error:' in line]
    errors = [error for error in errors if 'enable_if<false' not in error]
    expected = sorted(r['name'] for r in batch)
    names = []
    for line in errors:
        match = re.search(r'no matching function for call to [^a-z]*(surf\w+)',line)
        require(match, f'{label} unrelated diagnostic: {line}')
        names.append(match.group(1))
    require(sorted(names)==expected, f'{label} wanted {expected}, got {names}\n{log[:800]}')
    for row in batch:
        key = row['id']
        if row['form']=='read_value':
            pattern = rf'^{key}:.*required from here'
        else:
            pattern = rf'^{key}[:(].*error:.*{row["name"]}\b'
        require(re.search(pattern,log,re.MULTILINE), f'missing {key} {log[:700]}')


def mutation(work, prefix, good):
    # Keep the coordinate convertible from int. The call alone should still compile.
    headers = list(prefix.rglob(HEADER))
    require(len(headers) == 1, 'Expected one installed surface header')
    path = headers[0]
    old = path.read_text()
    signature = CHANGED+'(T value, cudaSurfaceObject_t s, int x, int y, int layerface,'
    require(old.count(signature)==1,'mutation site changed')
    path.write_text(old.replace(signature,signature.replace('int layerface','unsigned int layerface')))
    compile_code(work,'mutant_calls',source(good,False))
    log = compile_code(work,'mutant_types',source(good), fail=True)
    errors = [line for line in log.splitlines() if 'error:' in line]
    expected = {r['id'] for r in good if r['name']==CHANGED}
    seen = set()
    for line in errors:
        key = line.split(':')[0]
        require(key in expected, 'Unexpected changed declaration: '+line)
        # GCC reports an unresolved overload here, so use the unique #line ID
        # and the cast diagnostic at line 3 of that specialization.
        if line.startswith(key+':3:') and 'static_cast' in line:
            seen.add(key)
    require(expected == seen, 'Unlocalized fault: '+str(sorted(expected-seen))+' '+log[:900])
    # Restoring only the expected coordinate type in the probe must recover all rows.
    corrected = [dict(r,args=r['args'].replace('int, cudaSurfaceBoundaryMode','unsigned int, cudaSurfaceBoundaryMode'))
                 if r['name']==CHANGED else r for r in good]
    compile_code(work,'mutant_corrected',source(corrected))
    return seen


def load_matrix():
    with (HERE / 'matrix.csv').open(newline='') as stream:
        reference = list(csv.DictReader(stream))
    types = list(dict.fromkeys(row['payload'] for row in reference))
    good = list(rows(types))
    recorded = [(r['probe'], r['payload'], r['function'], r['form'], r['cuda_exact_type'])
                for r in reference if r['cuda_call'] == 'accepted']
    expected = [(r['id'], r['payload'], r['name'], r['form'], f'{r["result"]} (*)({r["args"]})')
                for r in good]
    require(len(types) == 35 and len(reference) == len(good) == 735 and recorded == expected,
            'Generated checks disagree with the recorded CUDA signature matrix')
    info = json.loads((HERE / 'results.json').read_text())
    require(hashlib.sha256(source(good).encode()).hexdigest() == info['supported_source_sha256'],
            'Supported probe source differs from the recorded CUDA probe')

    with (HERE / 'unsupported.csv').open(newline='') as stream:
        rejected = list(csv.DictReader(stream))
    bad = list(rows(BAD))
    recorded_bad = [(r['payload'], r['function'], r['form']) for r in rejected
                    if r['cuda_call'] == 'rejected']
    require(len(rejected) == len(bad) == 84 and
            recorded_bad == [(r['payload'], r['name'], r['form']) for r in bad],
            'Generated negative checks disagree with the recorded CUDA rejections')
    return good, bad


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument('--build-dir', type=Path)
    source_group.add_argument('--prefix', type=Path)
    parser.add_argument('--config', default='Release')
    args = parser.parse_args()
    good, bad = load_matrix()

    with tempfile.TemporaryDirectory(prefix='surface-signatures-') as tmp:
        work = Path(tmp)
        relocated = work / 'relocated'
        if args.prefix:
            shutil.copytree(args.prefix.resolve(), relocated)
        else:
            original = work / 'install'
            sp.run(['cmake', '--install', str(args.build_dir.resolve()), '--config', args.config,
                    '--prefix', str(original)], check=True, stdout=sp.DEVNULL)
            original.rename(relocated)
        shutil.copytree(HERE / 'consumer', work / 'consumer')
        (work / 'consumer' / 'generated.cpp').write_text(source(good))
        launcher = os.environ.get('SCCACHE')
        cache_args = [f'-DCMAKE_CXX_COMPILER_LAUNCHER={launcher}'] if launcher else []
        sp.run(['cmake', '-S', str(work / 'consumer'), '-B', str(work / 'build'),
                f'-DCMAKE_PREFIX_PATH={relocated}', f'-DCMAKE_BUILD_TYPE={args.config}',
                *cache_args], check=True, stdout=sp.DEVNULL)

        compile_code(work, 'supported signatures', source(good))
        print('735/735 supported pairs match the recorded CUDA function types and calls', flush=True)
        for payload in BAD:
            for is_value_read in (False, True):
                batch = [r for r in bad if r['payload'] == payload and
                         (r['form'] == 'read_value') == is_value_read]
                reject_batch(work, batch, f'{payload}, value read={is_value_read}')
        print('84/84 unsupported calls rejected and localized', flush=True)
        changed = mutation(work, relocated, good)
        require(len(changed) == 35, 'Incomplete signed-coordinate fault control')
        print('Signed-coordinate fault detected in 35/35 affected signatures; 700 unaffected')


if __name__ == '__main__':
    main()
