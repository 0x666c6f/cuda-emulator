"""tools/k11_pair.py with a made-up packet, whole and with one part spoiled at a time.

Every commit, program, depfile and run here is synthetic. Two small repositories stand for the pair, so that no packet
of this file can pass for the real one. Nothing is compiled and no kernel runs."""
import copy, datetime, io, json, os, subprocess, sys, tempfile, unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'tools'))
import k11_pair as k
import proof_manifest as pm
from proof_manifest import hashed

T = '2026-01-0{}T0{}:00:00Z'.format
NOW = datetime.datetime(2026, 1, 9, tzinfo=datetime.timezone.utc)
SRC, SIM, WORK = '/build/consumer', '/build/emulator', '/build/work'
INPUTS, OUTPUTS = ('keys', 'slot', 'ctl', 'q_idx', 'head_w'), ('scores', 'sel')
HEADER = k.CUDA + 'kernels/common.cuh'


def repository(folder, files):
    folder.mkdir()
    env = {**os.environ, 'GIT_CONFIG_GLOBAL': os.devnull, 'GIT_CONFIG_NOSYSTEM': '1',
           **{f'GIT_{who}_{what}': v for who in ('AUTHOR', 'COMMITTER') for what, v in (('NAME', 'synthetic'), ('EMAIL', 'none'), ('DATE', T(1, 0)))}}

    def git(*a):
        return subprocess.run(['git', '-C', folder, *a], check=True, capture_output=True, env=env).stdout.decode().strip()
    git('init', '-q')
    for name, text in files.items():
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)
    git('add', '-A'), git('commit', '-qm', 'synthetic')
    return {'commit': git('rev-parse', 'HEAD'), 'tree': git('rev-parse', 'HEAD^{tree}')}


def setUpModule():
    global ROOT, PAIR, LEDGER, FILES
    tmp = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(tmp.cleanup)
    ROOT = Path(tmp.name)
    emulator = {k.CORE: '// core', 'emu/api.h': '// api', **{u: f'// {u}' for u in k.UNITS}}
    sim = repository(ROOT / 'emulator', emulator) | {'api': 1, 'abi': 2}
    consumer = {f: f'// {f}' for f in k.PINNED} | {
        k.SOURCE: f'mod scan_scores;\n#[test]\nfn {k.TEST}() {{\n    scan_scores::check();\n}}\n', HEADER: '#pragma once', k.OLD_EMULATOR + 'cuda_emu.h': '// old core',
        k.KERNEL: '#include "common.cuh"\nvoid k_dsa_scan_step() {}\nvoid k_dsa_scan() {}\nvoid k_dsa_select_step() {}\n',
        k.PIN: f'const COMMIT: &str = "{sim["commit"]}";\n'}
    src = {'name': 'sparkplug', **repository(ROOT / 'consumer', consumer)}
    rows = {k.ID: {'scope': 'functional'}, 'other::test': {'scope': 'functional'}}
    LEDGER = json.dumps({'rows': rows, 'proof_requirements': sorted(pm.PROVENANCE)}).encode()
    PAIR = {'consumer': src, 'emulator': sim, 'roster': {'count': 2, 'sha256': pm.digest(rows)}, 'ledger_sha256': hashed(LEDGER)}
    FILES = {**{f'{SRC}/{f}': b for f, b in consumer.items()}, **{f'{SIM}/{f}': b for f, b in emulator.items()}}


class Packet:
    """The parts of a whole packet. A test changes some of them, and `seal` writes the files."""

    def __init__(self):
        self.artifacts, self.after = {}, []
        self.programs = {r: self.file(b'\x7fELF synthetic ' + r.encode()) for r in k.PROGRAMS}
        self.pair = {s: copy.deepcopy(PAIR[s]) for s in ('consumer', 'emulator')}
        self.streams, self.bytes, self.cases, self.launches = {}, {}, [], []
        for c, (idim, ih, own) in enumerate(k.CALLS):
            want, rows, names = k.expected(c), 3 * own, {}
            shapes = {'q_idx': ('bf16', [rows, ih, idim], [ih * idim * 2, idim * 2, 2]), 'head_w': ('f32', [rows, ih], [ih * 4, 4]),
                      'scores': ('f32', [rows, 700], [2800, 4]), 'sel': ('i32', [rows, 64], [256, 4])}
            for n in INPUTS + OUTPUTS:
                name = names[n] = f'{n}{c // 8 * 8 if n in INPUTS[:3] else c:02}'
                if name in self.streams:
                    continue
                edge = {'scores': k.UNSET * 32, 'sel': k.SEL_FILL * 128}.get(n, b'')
                b = self.bytes[name] = edge + want[n] + edge
                dtype, shape, strides = shapes.get(n, ('u8', [len(b)], [1]))
                self.streams[name] = {'name': name, 'bytes': len(b), 'sha256': None, 'dtype': dtype, 'shape': shape, 'strides': strides, 'offset': len(edge), 'alias': None,
                                      'nonfinite': 'none' if dtype in pm.INTS else 'bits', **({'prefill': edge[:4 if n == 'scores' else 1].hex(), 'guard': [128, 128]} if edge else {})}
            self.cases.append({'ordinal': c, 'seed': 'none: a fixed hash of the index', 'streams': list(names.values()),
                               'scalars': {'idx_dim': idim, 'idx_heads': ih, 'entry_rows': own, 'rows': rows, 'sm_count': 48}})
            both, scalars = k.dispatch(c)
            args = [{'name': n, 'stream': names[n], 'offset': 128 if n in OUTPUTS else 0} if n in names else {'name': n, 'type': 'u64', 'value': 0} for n in k.POINTERS]
            args += [{'name': n, 'type': t, 'value': v} for n, t, v in scalars]
            self.launches += [{'case': c, 'kernel': f, 'grid': g, 'block': b, 'shared_bytes': s, 'args': copy.deepcopy(args)} for f, g, b, s in both]
        self.captures = {side: {n: b for n, b in self.bytes.items() if n.startswith(OUTPUTS)} for side in (k.REFERENCE, pm.CPU)}
        self.run = {side: {} for side in self.captures}
        self.wrong = {'q': self.changed('q_idx00', 0), 'scores': self.changed('scores00', 128), 'guard': self.changed('sel00', 127), 'dispatch': copy.deepcopy(self.launches)}
        self.wrong['dispatch'][0]['grid'][0] = 95
        look = lambda utc: {'utc': utc, **{s: {'commit': v['commit'], 'tree': v['tree'], 'changed': []} for s, v in self.pair.items()}}
        self.clean = {'schema': 'k11-pair/1', 'before': look(T(2, 0)), 'after': look(T(2, 9)), 'producers': dict(self.programs)}
        self.selector = {'schema': 'k11-pair/1', 'selector': k.ID, 'launcher': 'spk_k_dsa_index', 'wrapper': 'k11_emu_index',
                         'files': {f: hashed(FILES[f'{SRC}/{f}'].encode()) for f in k.PINNED}}
        self.toolchain = {'schema': 'k11-pair/1', 'compiler': 'g++', 'version': 'synthetic', 'arch': 'aarch64', 'flags': [*sorted(k.FLAGS), '-O2'], 'environment': {}}
        self.elf = {'schema': 'k11-pair/1', 'programs': dict(self.programs), 'loaded': {'/lib/libc.so.6': '0' * 64}, 'cubin': None}
        self.controls = {'schema': 'k11-pair/1', 'mutant_sha256': self.programs[k.MUTANT],
                         'guard': {'where': 'sel00', 'index': 127, 'expected': 'a5', 'mutated': 'a4', 'exit': 1, 'control_exit': 0},
                         'wrong_commit': [{'side': s, 'exit': 1, 'control_exit': 0, 'target': {**copy.deepcopy(self.pair), s: {**self.pair[s], 'commit': '9' * 40}}} for s in self.pair]}
        self.private = {f'{WORK}/oracle.cpp': '// oracle', f'{WORK}/driver.cpp': '// driver', f'{WORK}/k11_dsa.cu': '// mutated kernel', '/usr/include/math.h': '// system'}
        core, kernel, math = f'{SIM}/{k.CORE}', f'{SRC}/{k.KERNEL}', '/usr/include/math.h'
        run = lambda kernel: [[f'{WORK}/driver.cpp', core, kernel, f'{SRC}/{HEADER}', math], *([f'{SIM}/{u}', core, math] for u in k.UNITS)]
        self.units = {k.REFERENCE: [[f'{WORK}/oracle.cpp', math]], pm.CPU: run(kernel), k.MUTANT: run(f'{WORK}/k11_dsa.cu')}
        self.closure = {'schema': 'k11-pair/1', 'roots': {'consumer': SRC, 'emulator': SIM}, 'workdir': WORK, 'files': None, 'programs': None}
        self.classes = {key: pm.OPEN[1] if key in k.LIVE else pm.CLOSED for key in pm.PROVENANCE}
        self.proof, self.entry, self.other, self.manifest = {}, {}, {}, {}

    def file(self, b):
        b = b if isinstance(b, bytes) else (b if isinstance(b, str) else json.dumps(b)).encode()
        self.artifacts[hashed(b)] = b
        return hashed(b)

    def changed(self, name, i):
        b = bytearray(self.bytes[name])
        b[i] ^= 1
        return bytes(b)

    def fault(self, name, kind, breaks, where, index, a, b, record):
        w = {'where': where, 'index': index, 'expected': a, 'mutated': b}
        return {'name': name, 'defect': 'synthetic', 'kind': kind, 'breaks': breaks, 'predicted_utc': T(1, 5), 'predicted': w, 'observed_utc': T(2, 8), 'observed': dict(w),
                'exit': 1, 'control_exit': 0, 'record_sha256': self.file(record)}

    def seal(self, folder):
        code = {**FILES, **self.private}
        source = lambda f: {'path': f, 'sha256': self.file(FILES[f'{SRC}/{f}'])}
        if self.closure['files'] is None:
            self.closure['files'] = {f: self.file(code[f]) for units in self.units.values() for u in units for f in u}
        if self.closure['programs'] is None:
            self.closure['programs'] = {r: {'sha256': self.programs[r], 'units': [
                {'source': u[0], 'object_sha256': self.file(f'object {r != k.REFERENCE} {u}'), 'depfile_sha256': self.file(f'{WORK}/x.o: ' + ' \\\n '.join(u) + '\n')} for u in units]}
                for r, units in self.units.items()}
        controls = copy.deepcopy(self.controls)
        controls['guard'].setdefault('record_sha256', self.file(self.wrong['guard']))
        for c in controls['wrong_commit']:
            c['record_sha256'] = self.file(c.pop('target'))
        documents = {k.CLEAN: self.clean, k.SELECTOR: self.selector, k.TOOLCHAIN: self.toolchain, k.ELF: self.elf, k.CONTROLS: controls, k.CLOSURE: self.closure}
        for name, s in self.streams.items():
            s['sha256'] = s['sha256'] or self.file(self.bytes[name])
        hexa = lambda b, i: '%02x' % b[i]
        proof = {
            'author': 'maker', 'selector': k.ID, 'source': source(k.SOURCE), 'case_sha256': self.file(FILES[f'{SRC}/{k.SOURCE}'].split('\n', 1)[1].strip()),
            'kernels': [source(k.KERNEL)], 'headers': [source(HEADER)], 'reference': {'path': 'oracle.cpp', 'sha256': self.file('// oracle')},
            'reference_run_sha256': None, 'cases': self.cases, 'inputs': [s for s in self.streams.values() if 'guard' not in s], 'outputs': [s for s in self.streams.values() if 'guard' in s],
            'launches': self.launches, 'refusals': [],
            'falsifiers': [self.fault('query', 'altered_input', 'inputs', 'q_idx00', 0, hexa(self.bytes['q_idx00'], 0), hexa(self.wrong['q'], 0), self.wrong['q']),
                           self.fault('kernel', 'compiled_mutant', 'outputs', 'scores00', 128, hexa(self.bytes['scores00'], 128), hexa(self.wrong['scores'], 128), self.wrong['scores']),
                           self.fault('grid', 'altered_record', 'dispatch', 'dispatch', 0, 'grid.x=96', 'grid.x=95', self.wrong['dispatch'])],
            'provenance': {key: {'path': key, 'class': c, 'sha256': self.file(documents[key]) if key in documents else self.file('synthetic ' + key) if c == pm.CLOSED else None}
                           for key, c in self.classes.items()}} | self.proof
        labels = {l: {'state': 'not_run', 'receipt_sha256': None} for l in pm.LABELS}
        labels[pm.TRACE] = {'state': 'pass', 'receipt_sha256': self.file('synthetic trace')}
        for side, captures in self.captures.items():
            r = {'schema': pm.RUN, 'id': k.ID, 'side': side, **self.pair, 'selector': k.ID, 'command': 'none', 'host': 'synthetic', 'producer_sha256': self.programs[side],
                 'started_utc': T(2, 1), 'finished_utc': T(2, 2), 'exit': 0, 'passed': 1, 'skipped': 0, 'streams': {n: s['sha256'] for n, s in self.streams.items()},
                 'launches': None if side == k.REFERENCE else self.launches, 'refusals': []} | self.run[side]
            h = self.file(r)
            (folder / 'runs' / h).mkdir(parents=True)
            for n, b in captures.items():
                (folder / 'runs' / h / n).write_bytes(b)
            if side == k.REFERENCE:
                proof['reference_run_sha256'] = h
            else:
                labels[side] = {'state': 'pass', 'receipt_sha256': h}
        plan = {'id': 'other::test', 'axis': 'kernel', 'state': 'planned', 'reason': 'none', 'next_gate': 'none', 'limits': None, 'proof': None, 'review': None,
                'labels': {l: {'state': 'not_run', 'receipt_sha256': None} for l in pm.LABELS}}
        entry = plan | {'id': k.ID, 'state': 'cpu_match', 'reason': None, 'limits': 'synthetic', 'labels': labels, 'proof': proof} | self.entry
        for h, b in self.artifacts.items():
            (folder / h).write_bytes(b)
        self.folder = folder
        for change in self.after:
            change(proof, labels)
        return {'schema': pm.SCHEMA, **self.pair, 'roster': {**PAIR['roster'], 'ledger_sha256': PAIR['ledger_sha256'], 'kernel_scopes': ['functional']}, 'entries': [entry, plan | self.other]} | self.manifest


class K11Pair(unittest.TestCase):
    def saved(self, p, body, calls=range(24), through=()):
        """Gives the outputs of some calls the buffers that they started from."""
        for c in calls:
            for n, edge, b in (('scores', k.UNSET * 32, k.UNSET), ('sel', k.SEL_FILL * 128, body)):
                s, name = p.streams[f'{n}{c:02}'], f'before_{n}{c:02}'
                b = p.bytes[name] = edge + b * ((s['bytes'] - 256) // len(b)) + edge
                p.streams[name] = {'name': name, 'bytes': len(b), 'sha256': None, 'dtype': 'u8', 'shape': [len(b)], 'strides': [1], 'offset': 0, 'alias': None, 'nonfinite': 'none'}
                s['alias'] = {'stream': name, 'offset': 0}
                p.cases[c]['streams'].append(name)
                for l in through:  # these launches get the pointer by the name of the first buffer
                    next(a for a in p.launches[2 * c + l]['args'] if a['name'] == n)['stream'] = name
        return p

    def check(self, p, **more):
        with tempfile.TemporaryDirectory(dir=ROOT) as d:
            m = p.seal(Path(d))
            return k.check(m, LEDGER, Path(d), ROOT / 'consumer', ROOT / 'emulator', 'maker', **{'pair': PAIR, 'now': NOW, **more})

    def refused(self, cases, packet=Packet, **more):
        for why, change in cases:
            with self.subTest(why):
                p = packet()
                change(p)
                with self.assertRaisesRegex(k.Wrong, why):
                    self.check(p, **more)

    def scores(self):
        """A packet of the scores alone: the selections are only there as they were before the run."""
        p = self.saved(Packet(), k.SEL_FILL)
        for c in range(24):
            name = f'sel{c:02}'
            before = p.streams.pop('before_' + name)
            p.cases[c]['streams'].remove('before_' + name)
            p.bytes[name] = p.bytes.pop('before_' + name)
            s = p.streams[name]
            del s['guard'], s['prefill']
            s.update(alias=None, bytes=before['bytes'], offset=0)
            for captures in p.captures.values():
                del captures[name]
        p.wrong['guard'] = p.changed('scores00', 127)
        p.controls['guard'].update(where='scores00', expected='7f', mutated='7e')
        return p

    def test_whole_packet(self):
        r = self.check(Packet())
        self.assertEqual((r['calls'], r['launches'], r['certified']), (24, 48, 0))
        self.assertEqual(r['missing'], [pm.DEVICE, pm.CPU_ROUTE, pm.CUDA_ROUTE, pm.COVERAGE, 'signed independent decision'])
        self.assertIn(f'{WORK}/driver.cpp', r['to_read']['private files of the build, which no commit has'])

    def test_outputs_before_the_run(self):
        count = 'selected positions that equal their saved initial bytes, so that a missing write is not seen'
        found = 'selection fill in the saved bytes'
        told = 'unverified: declared, and saved for {} of 24 calls'.format
        same = 'unverified: saved, but {} of 20736 selected positions have their right value before the run'.format
        # The packet declares a5 every time. Without saved bytes that shows nothing.
        self.assertEqual(self.check(Packet())['outputs_before_the_run'], {'scores': told(0), 'sel': told(0), found: [], count: None})
        for body, through, kept, sel in ((b'\0', (), 136, same(136)), (b'\xa5', (0, 1), 0, 'saved'), (b'\xff', (1,), 2232, same(2232))):
            with self.subTest(body):
                p = self.saved(Packet(), body, through=through)
                self.assertEqual({s['prefill'] for n, s in p.streams.items() if n.startswith('sel')}, {'a5'})
                self.assertEqual(self.check(p)['outputs_before_the_run'], {'scores': 'saved', 'sel': sel, found: [body.hex()], count: kept})
        for body, kept in ((b'\xa5', 0), (b'\0', 6)):
            self.assertEqual(self.check(self.saved(Packet(), body, [3]))['outputs_before_the_run'], {'scores': told(1), 'sel': told(1), found: [body.hex()], count: kept})

    def test_wrong_outputs_before_the_run(self):
        def spoiled(name, i):
            def change(p):
                self.saved(p, b'\0')
                p.bytes[name] = p.changed(name, i)
            return change

        def other(change):
            return lambda p: (self.saved(p, b'\0'), change(p))

        def longer(p):
            p.bytes['before_sel00'] += b'\xa5'
            p.streams['before_sel00'].update(bytes=1025, shape=[1025])

        def as_input(p):
            fault = p.fault
            b = p.changed('before_sel00', 0)
            p.fault = lambda name, *a: fault(name, *a) if name != 'query' else fault(name, 'altered_input', 'inputs', 'before_sel00', 0, 'a5', 'a4', b)
        self.refused([
            ('sel00: changed alias guard', spoiled('before_sel00', 127)),
            ('scores00: changed alias guard', spoiled('before_scores00', 128 + 8400)),
            ('before_sel00: its elements do not start as one fill', spoiled('before_sel00', 128)),
            ('before_scores00: its elements do not start as one fill', spoiled('before_scores00', 128)),
            ('before_sel00 is not the whole of sel00', other(longer)),
            ('sel00: changed alias guard', other(lambda p: p.streams['sel00'].update(alias={'stream': 'keys00', 'offset': 0}))),
            ('call 0: its streams are not its six', lambda p: (self.saved(p, b'\0', [1]), p.cases[0]['streams'].append('before_sel01'))),
            ('before_sel00 is an output before the run, not an input', other(as_input))])
        # proof_manifest.py finds a wrong guard by the bytes after the run. This tool also looks at the saved ones.
        p = self.saved(Packet(), b'\0')
        p.bytes['before_sel00'] = p.changed('before_sel00', 127)
        with tempfile.TemporaryDirectory(dir=ROOT) as d, mock.patch.object(pm, 'check'), self.assertRaisesRegex(k.Wrong, 'before_sel00: a guard has not its fill before the run'):
            k.check(p.seal(Path(d)), LEDGER, Path(d), ROOT / 'consumer', ROOT / 'emulator', 'maker', pair=PAIR, now=NOW)

    def only_a_guard(self, p):
        fault, b = p.fault, p.changed('scores00', 126)
        p.fault = lambda name, kind, breaks, *a: fault(name, kind, breaks, *a) if name != 'kernel' else fault(name, kind, breaks, 'scores00', 126, 'c0', 'c1', b)

    def test_scores_only(self):
        r = self.check(self.scores(), scores_only=True)
        self.assertEqual((r['scope'], r['calls'], r['launches'], r['certified'], r['selection_sha256']), ('scores only', 24, 48, 0, None))
        self.assertEqual(r['outputs_before_the_run'], {'scores': 'saved', 'sel': 'not checked: the packet has these buffers only before the run'})
        self.assertEqual(r['missing'], [pm.DEVICE, pm.CPU_ROUTE, pm.CUDA_ROUTE, pm.COVERAGE, 'signed independent decision', 'the selections of all calls'])
        whole = self.check(Packet())
        self.assertEqual((whole['scope'], whole['scores_sha256']), ('scores and selections', r['scores_sha256']))
        self.assertIsNotNone(whole['selection_sha256'])

        def one_output(p):
            p.streams['sel05'].update(guard=[128, 128], prefill='a5', offset=128)
            p.bytes['sel05'] = k.expected(5)['sel'].join([k.SEL_FILL * 128] * 2)
            for captures in p.captures.values():
                captures['sel05'] = p.bytes['sel05']

        def no_start(p):
            p.streams['scores05']['alias'] = None
            p.cases[5]['streams'].remove('before_scores05')
            del p.streams['before_scores05']

        def as_input(p):
            fault, b = p.fault, p.changed('sel00', 200)
            p.fault = lambda name, *a: fault(name, *a) if name != 'query' else fault(name, 'altered_input', 'inputs', 'sel00', 200, 'a5', 'a4', b)

        def kernel(**new):
            def change(p):
                fault = p.fault
                p.fault = lambda name, kind, *a: fault(name, new.get('kind', kind) if name == 'kernel' else kind, *a)
            return change

        def byte(name, i):
            return lambda p: p.bytes.update({name: p.changed(name, i)})

        def written(i):
            def change(p):
                b = p.changed('scores07', i)
                p.bytes['scores07'] = b
                for captures in p.captures.values():
                    captures['scores07'] = b
            return change

        def no_program(p):
            for d in (p.clean['producers'], p.elf['programs'], p.units):
                d.pop(k.MUTANT)
            kernel(kind='altered_input')(p)
            p.controls['mutant_sha256'] = None
        at = lambda p, i, n: next(a for a in p.launches[i]['args'] if a['name'] == n)
        self.refused([
            ('call 5: sel05 is no buffer of its own for sel', one_output),
            ('only 23 of 24 calls have their scores before the run', no_start),
            ('sel00 is an output before the run, not an input', as_input),
            ('call 3: sel03 is not the buffer of the selections before the run', byte('sel03', 0)),
            ('call 3: sel03 is not the buffer of the selections before the run', byte('sel03', 128)),
            ('call 3: sel03 is not the buffer of the selections before the run', lambda p: p.bytes.update(sel03=k.expected(3)['sel'].join([k.SEL_FILL * 128] * 2))),
            ('before_scores03: its elements do not start as one fill', byte('before_scores03', 128)),
            ('scores03: changed alias guard', byte('before_scores03', 127)),
            ('sel03 is laid out as', lambda p: p.streams['sel03'].update(dtype='u32')),
            ('sel does not point to its first element', lambda p: at(p, 1, 'sel').update(offset=0)),
            ('sel is another buffer than in the scan', lambda p: at(p, 1, 'sel').update(stream='scores00')),
            ('24 calls and 47 launches', lambda p: p.launches.pop()),
            ('topk is 63, not 64', lambda p: at(p, 11, 'topk').update(value=63)),
            ('scores07, REFERENCE capture: byte 128 is not', written(128)),
            ('scores07: a guard was written', written(0)),
            ('guard control: not in a guard', lambda p: p.controls['guard'].update(where='sel00')),
            ('no falsifier changes the kernel or its input and breaks outputs', kernel(kind='altered_record')),
            ('no compiled_mutant that breaks outputs', kernel(kind='altered_input')),
            ('producers has the fields', no_program),
            ('falsifier kernel: the difference is outside output elements', self.only_a_guard),
            ('the mutant must fail', lambda p: p.after.append(lambda proof, _: proof['falsifiers'][1].update(exit=0))),
            ('of another mutant', lambda p: p.controls.update(mutant_sha256='0' * 64)),
            ('the mutant changes no byte', lambda p: p.private.update({f'{WORK}/k11_dsa.cu': FILES[f'{SRC}/{k.KERNEL}']})),
            ('wrong commit controls of', lambda p: p.controls['wrong_commit'].pop()),
            ('stale or other consumer', lambda p: p.pair['consumer'].update(commit='9' * 40)),
            ('stale or other emulator', lambda p: p.pair['emulator'].update(tree='9' * 40)),
            ('checkout was not the clean pinned commit', lambda p: p.clean['after']['emulator'].update(changed=['a'])),
            ('ran another program than the one built', lambda p: p.run[pm.CPU].update(producer_sha256=p.file(b'\x7fELF another'))),
            ('ordinary CPU route needs its own review', lambda p: p.after.append(lambda proof, labels: self.route(p, labels))),
        ], self.scores, scores_only=True)
        # No packet passes in both ways.
        nothing = lambda p: None
        self.refused([('call 0: sel00 is no buffer of its own for sel', nothing)], self.scores)
        self.refused([('call 0: sel00 is no buffer of its own for sel', nothing)], scores_only=True)
        self.refused([('call 0: sel00 is no buffer of its own for sel', nothing)], lambda: self.saved(Packet(), k.SEL_FILL), scores_only=True)

    def test_the_compiled_mutant_is_mandatory(self):
        def kinds(p, **new):
            fault = p.fault
            p.fault = lambda name, kind, *a: fault(name, new.get(name, kind), *a)

        def no_program(p, *kept):
            for name, d in (('clean', p.clean['producers']), ('elf', p.elf['programs']), ('closure', p.units)):
                if name not in kept:
                    d.pop(k.MUTANT)
            p.controls['mutant_sha256'] = None
        self.assertEqual(self.check(Packet())['controls_that_change_an_output'], ['compiled_mutant'])
        need = 'no compiled_mutant that breaks outputs'
        with mock.patch.object(pm, 'check'):  # the rule is this tool's own, whatever proof_manifest.py takes
            self.refused([(need, lambda p: kinds(p, kernel='altered_input'))])
        self.refused([
            (need, lambda p: kinds(p, kernel='altered_input')),  # its program is there, but it changed nothing
            ('grid: a compiled mutant that breaks dispatch, not outputs', lambda p: kinds(p, grid='compiled_mutant')),  # also beside a good one
            ('falsifier kernel: the difference is outside output elements', self.only_a_guard),
            ('producers has the fields', lambda p: (kinds(p, kernel='altered_input'), no_program(p))),  # proof_manifest.py takes it
            ('producers has the fields', no_program),
            ('ELF receipt is of other programs', lambda p: p.elf['programs'].pop(k.MUTANT)),
            ('closure programs has the fields', lambda p: p.units.pop(k.MUTANT)),
            ('of another mutant', lambda p: p.controls.update(mutant_sha256=None)),
            ('no falsifier changes the kernel or its input and breaks outputs', lambda p: kinds(p, kernel='altered_record'))])

    def test_header_named_twice(self):
        p = Packet()  # as g++ 13 does in the depfiles of the K08 and P1 units
        p.units[pm.CPU][0].append(f'{SIM}/{k.CORE}')
        self.assertEqual(self.check(p)['certified'], 0)

    def test_not_the_real_pair(self):
        with self.assertRaisesRegex(k.Wrong, 'stale or other consumer: the pair is daa208b9'):
            self.check(Packet(), pair=k.PAIR)

    def test_the_sources_expectation(self):
        self.assertEqual(len(k.CALLS), 24)
        self.assertEqual([k.dispatch(c)[0][0][3] for c in (0, 3, 7, 8, 11, 15, 16, 17, 23)], [35856, 42048, 42048, 19488, 25728, 25728, 40224, 48192, 48192])
        ctl = k.expected(0)['ctl']  # position at 8, top_p at 92, all else zero
        self.assertEqual([(i % 512, ctl[i]) for i in range(1536) if ctl[i]], [(8, 44), (9, 1), (94, 128), (95, 63), (8, 178), (9, 2), (94, 128), (95, 63), (8, 40), (94, 128), (95, 63)])
        whole = [k.expected(c) for c in range(24)]
        self.assertEqual([sum(len(w[n]) for w in whole) for n in OUTPUTS], [907200, 82944])
        unset = sum(w['scores'][i:i + 4] == k.UNSET for w in whole for i in range(0, len(w['scores']), 4))
        self.assertEqual((unset, 907200 // 4 - unset), (119160, 107640))

    def test_the_command(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as d:
            f = Path(d)
            (f / 'a').mkdir()
            (f / 'm').write_text(json.dumps(Packet().seal(f / 'a')))
            (f / 'l').write_bytes(LEDGER)
            a = [str(f / 'm'), '--ledger', str(f / 'l'), '--artifacts', str(f / 'a'), '--consumer', str(ROOT / 'consumer'), '--emulator', str(ROOT / 'emulator'), '--author', 'maker']
            with mock.patch.object(k, 'PAIR', PAIR), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(k.main(a), 0)
            self.assertEqual(json.loads(out.getvalue())['manifest_sha256'], hashed((f / 'm').read_bytes()))
            (f / 'b').mkdir()
            (f / 's').write_text(json.dumps(self.scores().seal(f / 'b')))
            only = [str(f / 's'), *a[1:4], str(f / 'b'), *a[5:]]
            for more, code, text in (([], 1, 'refused: call 0: sel00 is no buffer of its own'), (['--scores-only'], 0, '"scope": "scores only"'), (['--scores'], None, '')):
                with mock.patch.object(k, 'PAIR', PAIR), redirect_stdout(io.StringIO()) as out, mock.patch('sys.stderr', io.StringIO()):
                    if code is None:
                        self.assertRaises(SystemExit, k.main, only + more)
                    else:
                        self.assertEqual(k.main(only + more), code)
                self.assertIn(text, out.getvalue())
            for text, why in ((None, 'refused: stale or other consumer'), ('{}', 'refused: stale or other'), ('[]', 'refused: the manifest is no object'), ('{', 'refused: the manifest is no JSON')):
                if text:
                    (f / 'm').write_text(text)
                with redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(k.main(a), 1)
                self.assertIn(why, out.getvalue())

    def test_pair(self):
        old = {'commit': 'cc2f3d2522b6a2cd01f70545df0277b398a8eae1', 'tree': '59bb75bc572b85540d157be75d67e0e2a36cbeb5'}
        self.refused([
            ('stale or other consumer', lambda p: p.pair['consumer'].update(old)),
            ('stale or other emulator', lambda p: p.pair['emulator'].update(commit='37a076899a3919eb8b0de2b8df8abc3dcc7f9ded')),
            ('stale or other emulator', lambda p: p.pair['emulator'].update(abi=1)),
            ('REFERENCE run is of other commits', lambda p: p.run[k.REFERENCE].update(consumer={'name': 'sparkplug', **old})),
            ('author differs', lambda p: p.proof.update(author='somebody')),
            ('is no cpu_match', lambda p: p.entry.update(state='planned', reason='x', limits=None, proof=None, labels={l: {'state': 'not_run', 'receipt_sha256': None} for l in pm.LABELS})),
            ('speaks for more than this test', lambda p: p.other.update(state='held')),
            ('ordinary CPU route needs its own review', lambda p: p.after.append(lambda proof, labels: self.route(p, labels)))])
        with self.assertRaisesRegex(k.Wrong, 'another ledger'):
            self.check(Packet(), pair={**PAIR, 'ledger_sha256': '0' * 64})
        with self.assertRaisesRegex(k.Wrong, 'another roster'):
            self.check(Packet(), pair={**PAIR, 'roster': {**PAIR['roster'], 'count': 3}})
        with self.assertRaisesRegex(k.Wrong, 'the consumer checkout has another tree'):
            k.Checkout(ROOT / 'consumer', {**PAIR['consumer'], 'tree': '0' * 40}, 'consumer')
        with self.assertRaisesRegex(k.Wrong, 'git rev-parse failed'):
            k.Checkout(ROOT / 'consumer', PAIR['emulator'], 'consumer')
        with self.assertRaisesRegex(k.Wrong, 'the consumer commit pins another emulator'):
            wrong = subprocess.run(['git', '-C', ROOT / 'emulator', '-c', 'user.name=x', '-c', 'user.email=x', 'commit-tree', PAIR['emulator']['tree'], '-m', 'x'],
                                   check=True, capture_output=True).stdout.decode().strip()
            p, other = Packet(), {**PAIR, 'emulator': {**PAIR['emulator'], 'commit': wrong}}
            p.pair['emulator']['commit'] = wrong
            self.check(p, pair=other)

    def test_other_sources(self):
        def named(*files, key='headers'):
            def change(p):
                v = [{'path': f, 'sha256': p.file(text)} for f, text in files]
                p.proof[key] = v if key == 'headers' else v[0]
            return change
        self.refused([
            ('the case is not this test', lambda p: p.proof.update(case_sha256=p.file('mod scan_scores;'))),
            ('other source or kernels', named((k.GENERATOR, FILES[f'{SRC}/{k.SOURCE}']), key='source')),
            ('common.cuh has not the bytes of the pair', named((HEADER, '// other'))),
            ('new.cuh is not in commit', named((HEADER, FILES[f'{SRC}/{HEADER}']), (k.CUDA + 'kernels/new.cuh', '// new')))])

    def route(self, p, labels):
        """An ordinary run whose record is in order: this tool still says nothing about it."""
        r = json.loads((p.folder / labels[pm.CPU]['receipt_sha256']).read_bytes())
        b = json.dumps(r | {'side': pm.CPU_ROUTE, 'streams': None, 'launches': None, 'refusals': None}).encode()
        (p.folder / hashed(b)).write_bytes(b)
        labels[pm.CPU_ROUTE] = {'state': 'pass', 'receipt_sha256': hashed(b)}

    def test_calls(self):
        def swap(p):
            p.launches[0], p.launches[1] = p.launches[1], p.launches[0]

        def drop(p):
            del p.launches[-2:], p.cases[-1]
            for n in ('q_idx23', 'head_w23', 'scores23', 'sel23'):
                del p.streams[n]
                for c in p.captures.values():
                    c.pop(n, None)
        at = lambda p, i, n: next(a for a in p.launches[i]['args'] if a['name'] == n)
        self.refused([
            ('23 calls and 46 launches', drop),
            ('24 calls and 47 launches', lambda p: p.launches.pop()),
            ('24 calls and 49 launches', lambda p: p.launches.append(copy.deepcopy(p.launches[-1]))),
            ('call 0, k_dsa_scan_step: launched as k_dsa_select_step', swap),
            ('call 8, k_dsa_scan<1>: launched as k_dsa_scan<2>', lambda p: p.launches[16].update(kernel='k_dsa_scan<2>')),
            ('launched as .* \\[95, 1, 1\\]', lambda p: p.launches[4].update(grid=[95, 1, 1])),
            ('launched as .* \\[128, 1, 1\\]', lambda p: p.launches[4].update(block=[128, 1, 1])),
            ('with 48193 shared', lambda p: p.launches[46].update(shared_bytes=48193)),
            ('call 5, k_dsa_select_step: topk is 63, not 64', lambda p: at(p, 11, 'topk').update(value=63)),
            ('hs is ', lambda p: at(p, 0, 'hs').update(value='0x00000000')),
            ('window is ', lambda p: at(p, 0, 'window').update(type='u64')),
            ('qkv is not null', lambda p: at(p, 0, 'qkv').update(value=4096)),
            ('ctl does not point', lambda p: at(p, 0, 'ctl').update(offset=512)),
            ('scores is another buffer', lambda p: at(p, 1, 'scores').update(stream='q_idx00', offset=128)),
            ('not the fields of DsaP in order', lambda p: p.launches[0]['args'].reverse()),
            ('not the fields of DsaP in order', lambda p: p.launches[0]['args'].pop()),
            ('call 3: scalars', lambda p: p.cases[3]['scalars'].update(entry_rows=5)),
            ('q_idx00 is no buffer of its own', lambda p: p.streams['q_idx00'].update(alias={'stream': 'q_idx01', 'offset': 0})),
            ('its streams are not its six', lambda p: p.cases[3]['streams'].append('keys08'))])

    def test_bytes(self):
        def both(name, i):
            def change(p):
                b = bytes(p.changed(name, i))
                p.bytes[name] = b
                for c in p.captures.values():
                    if name in c:
                        c[name] = b
            return change
        self.refused([
            ('q_idx09, input: byte 7 is not', both('q_idx09', 7)),
            ('head_w09, input: byte 7 is not', both('head_w09', 7)),
            ('keys16, input: byte 9000 is not', both('keys16', 9000)),
            ('ctl00, input: byte 520 is not', both('ctl00', 520)),
            ('slot00, input: byte 264 is not', both('slot00', 264)),
            # A reference that agrees with a wrong run: a sentinel, a score, a selection.
            ('scores07, REFERENCE capture: byte 2927 is not', both('scores07', 128 + 2799)),
            ('scores23, REFERENCE capture: byte 128 is not', both('scores23', 128)),
            ('sel23, REFERENCE capture: byte 128 is not', both('sel23', 128)),
            ('sel01: a guard was written', both('sel01', 0)),
            ('scores01: a guard was written', both('scores01', 128 + 6 * 2800)),
            ('capture .*sel04 has other bytes', lambda p: p.captures[pm.CPU].update(sel04=p.changed('sel04', 300))),
            ('capture .*scores04 is no file', lambda p: p.captures[k.REFERENCE].pop('scores04')),
            ('is laid out as', lambda p: p.streams['scores02'].update(shape=[9, 350, 2], strides=[2800, 8, 4])),
            ('not compared bit for bit', lambda p: p.streams['q_idx02'].update(nonfinite='refused')),
            ('has not the guards', lambda p: p.streams['sel02'].update(guard=[64, 128])),
            ('no artifact', lambda p: p.after.append(lambda *_: (p.folder / p.streams['keys08']['sha256']).unlink())),
            ('has other bytes', lambda p: p.after.append(lambda *_: (p.folder / p.streams['keys08']['sha256']).write_bytes(b'x')))])

    def test_controls(self):
        def without(name):
            return lambda p: p.after.append(lambda proof, _: proof.update(falsifiers=[f for f in proof['falsifiers'] if f['name'] != name]))

        def edit(name, **v):
            return lambda p: p.after.append(lambda proof, _: next(f for f in proof['falsifiers'] if f['name'] == name).update(v))
        late = bytearray(Packet().wrong['scores'])
        late[90] ^= 1
        self.refused([
            ('falsifiers break only', without('query')), ('falsifiers break only', without('grid')), ('falsifiers break only', without('kernel')),
            ('no altered_input that breaks inputs', edit('query', kind='altered_record')),
            ('the mutant must fail', edit('kernel', exit=0)), ('the mutant must fail', edit('kernel', control_exit=1)),
            ('from the future', edit('kernel', observed_utc='2027-01-01T00:00:00Z')),
            ('kernel: its record is not the changed buffer', lambda p: p.wrong.update(scores=p.wrong['scores'][:-4])),
            ('kernel: its record first differs at byte 90', lambda p: p.wrong.update(scores=bytes(late))),
            ('grid: its record does not first differ', lambda p: p.wrong.update(dispatch=p.launches)),
            ('grid: its record is not the list of launches', lambda p: p.wrong.update(dispatch={})),
            ("wrong commit control: side 'both'", lambda p: p.controls['wrong_commit'][0].update(side='both')),
            ('it changes more than the consumer', lambda p: p.controls['wrong_commit'][0]['target']['emulator'].update(commit='8' * 40)),
            ('of another mutant', lambda p: p.controls.update(mutant_sha256='0' * 64)),
            ('guard control: not in a guard', lambda p: p.controls['guard'].update(index=128)),
            ('guard control: its record is not', lambda p: p.wrong.update(guard=p.bytes['sel00'] + b'x')),
            ('guard control: the changed one must fail', lambda p: p.controls['guard'].update(exit=0)),
            ('wrong commit controls of', lambda p: p.controls['wrong_commit'].pop()),
            ('it has the right commit', lambda p: p.controls['wrong_commit'][0].update(target=p.pair)),
            ('wrong consumer control: the changed one must fail', lambda p: p.controls['wrong_commit'][0].update(exit=0)),
            ('another receipt of this packet', lambda p: p.controls['guard'].update(record_sha256=p.file(p.wrong['scores']), where='scores00', index=0))])

    def test_build(self):
        def moved(p):
            p.programs[pm.CPU] = p.file(b'\x7fELF another')

        def script(p):
            for d in (p.programs, p.clean['producers'], p.elf['programs']):
                d[pm.CPU] = p.file(b'#!/bin/sh')
        self.refused([
            ('ran another program than the one built', moved),
            ('is no ELF file', script),
            ('two of the programs are the same', lambda p: p.clean['producers'].update(MUTANT=p.programs[pm.CPU])),
            ('before the build: the consumer checkout was not', lambda p: p.clean['before']['consumer'].update(changed=['a'])),
            ('after the build: the emulator checkout was not', lambda p: p.clean['after']['emulator'].update(tree='0' * 40)),
            ('older than the commits', lambda p: p.clean['before'].update(utc='2025-12-31T00:00:00Z')),
            ('run is not between', lambda p: p.clean['after'].update(utc=T(2, 1))),
            ('run is not between', lambda p: p.clean['after'].update(utc='2027-01-01T00:00:00Z')),
            ('selected files are not those', lambda p: p.selector['files'].update({k.WRAPPER: '0' * 64})),
            ('selected files are not those', lambda p: p.selector['files'].pop(k.GENERATOR)),
            ('another selector', lambda p: p.selector.update(selector='dsa::another')),
            ('compiled with None, not -ffp-contract=off', lambda p: p.toolchain['flags'].remove('-ffp-contract=off')),
            ('compiled with -fstrict-aliasing, not', lambda p: p.toolchain['flags'].append('-fstrict-aliasing')),
            ('compiled with -std=c\\+\\+20, not', lambda p: p.toolchain['flags'].append('-std=c++20')),
            ('flags that change the arithmetic', lambda p: p.toolchain['flags'].append('-Ofast')),
            ('flags that change the arithmetic', lambda p: p.toolchain['flags'].append('-ffp-contract=fast')),
            ('the environment changes', lambda p: p.toolchain['environment'].update(CPLUS_INCLUDE_PATH='/x')),
            ("arch 'sm_120'", lambda p: p.toolchain.update(arch='sm_120')),
            ('a flag is no text', lambda p: p.toolchain['flags'].append(7)),
            ('has no absolute path', lambda p: p.elf['loaded'].update({'libm.so.6': '0' * 64})),
            ('ELF receipt is of other programs', lambda p: p.elf['programs'].pop(k.MUTANT)),
            ('has no cubin', lambda p: p.elf.update(cubin='0' * 64)),
            ('no loaded libraries', lambda p: p.elf.update(loaded={})),
            ('has the fields', lambda p: p.elf.update(note='x')),
            ("schema 'k11-pair/0'", lambda p: p.elf.update(schema='k11-pair/0')),
            (f'{k.CLOSURE}: RECONCILABLE_OFFLINE is not for', lambda p: p.classes.update({k.CLOSURE: pm.OPEN[0]})),
            (f'{k.ELF}: RETAINED_SUFFICIENT is not for', lambda p: p.classes.update({k.ELF: pm.CLOSED})),
            ('device_capture.*: RETAINED_SUFFICIENT is not for', lambda p: p.classes.update(device_capture_producer_driver_hardware_raw_guarded_outputs=pm.CLOSED))])

    def test_closure(self):
        core, kernel, driver = f'{SIM}/{k.CORE}', f'{SRC}/{k.KERNEL}', f'{WORK}/driver.cpp'

        def late(change):
            """Changes the finished closure, whose files then differ from what the depfiles say."""
            def do(p):
                q = Packet()
                q.units = p.units
                with tempfile.TemporaryDirectory(dir=ROOT) as d:
                    q.seal(Path(d))
                p.artifacts.update(q.artifacts)
                p.closure = copy.deepcopy(q.closure)
                change(p.closure)
            return do

        def swap(role, old, new, text=None):
            def do(p):
                p.units[role] = [[new if f == old else f for f in u] for u in p.units[role]]
                if text is not None:
                    p.private[new] = text
            return do

        def shared(c):
            c['programs'][k.REFERENCE]['units'][0]['object_sha256'] = c['programs'][pm.CPU]['units'][0]['object_sha256']

        def twice(c):
            u = c['programs'][pm.CPU]['units']
            u.append({**u[0], 'object_sha256': c['programs'][k.MUTANT]['units'][0]['object_sha256']})

        def spoil(change):
            return lambda p: p.after.append(lambda *_: change(p.folder / p.closure['programs'][pm.CPU]['units'][0]['object_sha256']))
        self.refused([
            ('object: no artifact', spoil(Path.unlink)),
            ('object: artifact .* has other bytes', spoil(lambda f: f.write_bytes(b'x'))),
            ('driver.cpp: compiled twice', late(twice)),
            ('closure: no files', late(lambda c: c.update(files={}))),
            ('workdir is no absolute folder', lambda p: p.closure.update(workdir='build/work')),
            ('has not the bytes of the consumer commit', late(lambda c: c['files'].update({kernel: '0' * 64}))),
            ('has not the bytes of the emulator commit', late(lambda c: c['files'].update({core: '0' * 64}))),
            ('was read and is not in the closure', late(lambda c: c['files'].pop(f'{SRC}/{HEADER}'))),
            ('no unit read', late(lambda c: c['files'].update({f'{SIM}/emu/api.h': hashed(b'// api')}))),
            ('closure of MUTANT: it is of another program', late(lambda c: c['programs'][k.MUTANT].update(sha256='0' * 64))),
            ('units is no list with something', late(lambda c: c['programs'][pm.CPU].update(units=[]))),
            ('object is there twice', late(lambda c: c['programs'][pm.CPU]['units'].append(c['programs'][pm.CPU]['units'][0]))),
            ('shares an object', late(shared)),
            ('the depfile is of', late(lambda c: c['programs'][pm.CPU]['units'][0].update(source=kernel))),
            ('one checkout is inside', late(lambda c: c['roots'].update(emulator=SRC + '/emu'))),
            ('ambiguous Make wildcard', lambda p: (p.units[pm.CPU][0].append(f'{WORK}/*.h'), p.private.update({f'{WORK}/*.h': ''}))),
            ('is not in commit', lambda p: (p.units[pm.CPU][0].append(f'{SRC}/new.h'), p.private.update({f'{SRC}/new.h': ''}))),
            ('of the emulator that the pin replaces', lambda p: p.units[pm.CPU][0].append(f'{SRC}/{k.OLD_EMULATOR}cuda_emu.h')),
            ('cuda_emu.h stands in for a pinned file', swap(pm.CPU, core, f'{WORK}/cuda_emu.h', '// other core')),
            ('cuda_emu.h stands in for a pinned file', swap(k.MUTANT, core, f'{WORK}/cuda_emu.h', '// other core')),
            ('k11_dsa.cu stands in for a pinned file', swap(pm.CPU, kernel, f'{WORK}/k11_dsa.cu')),
            ('compiled without the pinned kernel', lambda p: p.units[pm.CPU][0].remove(kernel)),
            ('no kernel compiled with the pinned emulator', lambda p: p.units[pm.CPU][0].remove(core)),
            ('linked without the pinned adapters', lambda p: p.units[pm.CPU].pop()),
            ('reference is compiled with the emulator', lambda p: p.units[k.REFERENCE][0].append(core)),
            ('reference is compiled with the emulator', lambda p: p.units[k.REFERENCE][0].append(kernel)),
            ('the named reference is not in its program', swap(k.REFERENCE, f'{WORK}/oracle.cpp', f'{WORK}/other.cpp', '// other')),
            ('not compiled from a changed private file', swap(k.MUTANT, f'{WORK}/k11_dsa.cu', kernel)),
            ('the mutant changes no byte', lambda p: p.private.update({f'{WORK}/k11_dsa.cu': FILES[kernel]}))])


if __name__ == '__main__':
    unittest.main()
