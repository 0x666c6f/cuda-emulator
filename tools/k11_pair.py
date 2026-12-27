"""Checks the CPU packet of one test, the K11 scan and selection, for one exact pair of commits (tests/k11_pair/README.md).

    python3 -I tools/k11_pair.py MANIFEST.json --ledger LEDGER.json --artifacts DIR --consumer CHECKOUT --emulator CHECKOUT --author NAME [--scores-only]

tools/proof_manifest.py checks the form of any proof and cannot know what a test should have launched. This adds what the
sources of the pair say: the 24 calls, their 48 launches, every argument, the inputs, the scores and the selections, all
computed here, and that the build read the files of these two commits. It runs no kernel, signs nothing and grants no
coverage. The least that is missing, stale or different refuses the packet. With --scores-only the outputs are the scores alone,
and nothing is said about the selections."""
import argparse, datetime, functools, json, math, os, posixpath, re, struct, subprocess, sys
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import depfile_evidence as de
import proof_manifest as pm
from proof_manifest import Wrong, hashed, load, need, obj, same, sha, when

PAIR = {
    'consumer': {'name': 'sparkplug', 'commit': 'daa208b9142bcdd594e85aae89a371ba24d63e94', 'tree': 'f688c6de6ebe4e64ac78c69d02832eeffecf7f20'},
    'emulator': {'commit': '3618e8c6ee2b234952867a7675dc425323ff8b14', 'tree': '1c2148f27a817755739e3c50c48487d250e0a2e4', 'api': 1, 'abi': 2},
    'roster': {'count': 190, 'sha256': '87f788dd080fe06016b6c64f7f9dff12b188593854eddc9598badb7ad5db4f7e'},
    'ledger_sha256': '130dbd25c7efd0a10b9969b824d2867506454e7a4a210f782aedca03ce5e1187'}

TEST = 'the_scores_of_the_scan_are_the_references_sums'
ID = 'dsa::' + TEST
CUDA = 'crates/sparkplug-cuda/'
SOURCE, KERNEL, GENERATOR, WRAPPER = (CUDA + p for p in (
    'tests/dsa.rs', 'kernels/k11_dsa.cu', 'tests/common/scan_scores.rs', 'prototypes/hosttest/emu/k11_emu.cpp'))
PIN = CUDA + 'prototypes/hosttest_standalone/build.rs'
PINNED = (SOURCE, KERNEL, GENERATOR, WRAPPER, PIN, *(PIN.replace('build.rs', n) for n in ('Cargo.toml', 'Cargo.lock')))
OLD_EMULATOR = CUDA + 'prototypes/hosttest/emu/'  # beside the units: the emulator that the pinned one replaces
CORE, UNITS = 'emu/cuda_emu.h', ('emu/cuda_emu.cpp', 'adapters/sparkplug/runtime.cpp')
REFERENCE, MUTANT = 'REFERENCE', 'MUTANT'
PROGRAMS = (REFERENCE, pm.CPU, MUTANT)

ELF, CLEAN, SELECTOR, TOOLCHAIN, CLOSURE = (next(k for k in pm.BUILD if k.startswith(s)) for s in (
    'CPU_and', 'clean_', 'pinned_', 'target_', 'transitive_'))
CONTROLS = 'actual_mutation_control_receipts'
LIVE = pm.DEVICE_ONLY | {ELF, 'independent_target_receipt_and_revocation_check'}  # no CPU packet closes these
FLAGS = {'-std=c++17': '--?std=.*|-ansi', '-fno-strict-aliasing': '-f(no-)?strict-aliasing', '-ffp-contract=off': '-ffp-contract=.*'}  # the last of a kind counts
UNSAFE = re.compile(r'-Ofast|-ffast-math|-funsafe-math.*|-fassociative-math|-freciprocal-math|-ffinite-math-only|-fno-signed-zeros|-ffp-contract=(?!off$).*')
SEARCH = {'CPATH', 'C_INCLUDE_PATH', 'CPLUS_INCLUDE_PATH', 'GCC_EXEC_PREFIX', 'COMPILER_PATH', 'LIBRARY_PATH', 'LD_LIBRARY_PATH', 'LD_PRELOAD', 'LD_AUDIT'}
MISSING = (pm.DEVICE, pm.CPU_ROUTE, pm.CUDA_ROUTE, pm.COVERAGE)

# What the test does: scan_scores.rs, and the launcher spk_k_dsa_index of k11_dsa.cu.
GEOMETRIES, POSITIONS = ((128, 4), (64, 8), (248, 8)), (300, 690, 40)
CAPACITY, TOPK, SMS, EDGE = 700, 64, 48, 128
UNSET, SEL_FILL = struct.pack('<I', 0x7FC01234), b'\xa5'
POINTERS = 'qkv x q_idx wkp q_norm k_norm q_bias k_bias head_w x_ln sel from scores ctl slot'.split()
CALLS = [(idim, ih, own) for idim, ih in GEOMETRIES for own in range(1, 9)]


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def mix(i):
    x = i * 0x9E3779B97F4A7C15 & 0xFFFFFFFFFFFFFFFF
    x = (x << 29 | x >> 35) & 0xFFFFFFFFFFFFFFFF
    return (x * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF) >> 40


def noise(i):
    return f32(f32(mix(i) % 2001 / 1000) - 1)


def bf16(x):
    b = struct.unpack('<I', struct.pack('<f', x))[0]
    return b + 0x7FFF + (b >> 16 & 1) >> 16 & 0xFFFF


def e4m3(c):
    e, m = c >> 3 & 15, c & 7
    return math.copysign(math.ldexp(8 + m, e - 10) if e else math.ldexp(m, -9), -1 if c & 128 else 1)


@functools.lru_cache(None)
def geometry(idim, ih):
    """The inputs of a geometry: the keys, and the queries and head weights of its longest call. A shorter call has their start."""
    ikb = idim + 4
    keys = bytearray(mix(i + idim) & 255 for i in range(len(POSITIONS) * CAPACITY * ikb))
    for r in range(len(POSITIONS) * CAPACITY):
        at = r * ikb
        for i in range(at, at + idim):
            keys[i] ^= keys[i] & 127 == 127
        keys[at + idim:at + ikb] = struct.pack('<f', 2.0 ** -(mix(r + 5) % 13))
    rows = len(POSITIONS) * 8
    q = [bf16(noise(i + 11) * 2.0 ** (mix(i + 3) % 9 - 4)) for i in range(rows * ih * idim)]
    w = [f32(f32(0.05) * noise(i + 29)) for i in range(rows * ih)]
    return bytes(keys), struct.pack(f'<{len(q)}H', *q), struct.pack(f'<{len(w)}f', *w)


@functools.lru_cache(None)
def scored(idim, ih, r, e):
    """The scores of row r over the keys of entry e, each sum rounded to binary32 as the scalar code of scan_scores.rs."""
    keys, q, w = geometry(idim, ih)
    q = struct.unpack_from(f'<{ih * idim}H', q, r * ih * idim * 2)
    q = struct.unpack(f'<{ih * idim}f', struct.pack(f'<{ih * idim}I', *(v << 16 for v in q)))
    w = struct.unpack_from(f'<{ih}f', w, r * ih * 4)
    code, acc, out = [e4m3(c) for c in range(256)], array('f', [0]), array('f')
    # The largest row of an entry sees POSITIONS[e] + 8 positions; the one that is row r can see fewer.
    for s in range(POSITIONS[e] + 8):
        at = (e * CAPACITY + s) * (idim + 4)
        scale = struct.unpack_from('<f', keys, at + idim)[0]
        key = [code[c] * scale for c in keys[at:at + idim]]
        score = 0.0
        for h in range(ih):
            acc[0] = 0
            for x, y in zip(q[h * idim:(h + 1) * idim], key):
                acc[0] += x * y  # the product is exact, and storing the sum rounds it
            score = f32(score + f32(w[h] * max(acc[0], 0.0)))
        out.append(score)
    if sys.byteorder != 'little':
        out.byteswap()
    return out.tobytes()


@functools.lru_cache(None)
def expected(call):
    """What the call reads and writes: the logical bytes of each stream by its role."""
    idim, ih, own = CALLS[call]
    keys, q, w = geometry(idim, ih)
    rows = len(POSITIONS) * own
    # SpkStepCtl::default() with a position: every field is zero but top_p, at byte 92.
    ctl = b''.join((struct.pack('<QQ', 0, p).ljust(92, b'\0') + struct.pack('<f', 1)).ljust(512, b'\0') for p in POSITIONS)
    # index_keys[0] is an address: the packet has its offset in the keys. Then capacity_tokens and kv_layers.
    slot = b''.join((struct.pack('<Q', e * CAPACITY * (idim + 4)).rjust(136, b'\0').ljust(264, b'\0') + struct.pack('<QI', CAPACITY, 1)).ljust(296, b'\0')
                    for e in range(len(POSITIONS)))
    scores, sel = [], []
    for r in range(rows):
        e = r // own
        visible = POSITIONS[e] + r % own + 1
        if visible <= TOPK:
            scores.append(UNSET * CAPACITY)
            chosen = [s if s < visible else -1 for s in range(TOPK)]
        else:
            b = scored(idim, ih, r, e)[:visible * 4]
            scores.append(b + UNSET * (CAPACITY - visible))
            v = struct.unpack(f'<{visible}f', b)
            chosen = sorted(sorted(range(visible), key=lambda s: (v[s], s))[-TOPK:])  # of equal scores the last positions
        sel.append(struct.pack(f'<{TOPK}i', *chosen))
    return {'keys': keys, 'q_idx': q[:rows * ih * idim * 2], 'head_w': w[:rows * ih * 4], 'ctl': ctl, 'slot': slot,
            'scores': b''.join(scores), 'sel': b''.join(sel)}


def dispatch(call):
    """The two launches of a call: kernel, grid, block, shared bytes; and the scalars both get, in the order of DsaP."""
    idim, ih, own = CALLS[call]
    rows, per = len(POSITIONS) * own, min(own, 4)
    span = 256 if 256 * (idim + 4) <= 40960 else 128
    keys, row = span * (idim + 4), ih * (idim + 1) * 4
    while per > 1 and keys + per * row > 49152:
        per -= 1
    scan = 'k_dsa_scan_step' if (idim, ih) == (128, 4) else f'k_dsa_scan<{per}>'
    hs = f32(1 / f32(f32(math.sqrt(idim)) * f32(math.sqrt(ih))))
    scalars = [('ctl_stride', 'u64', 512), ('slot_stride', 'u64', 296), ('start_position', 'u64', 0),
               ('hs', 'f32', '0x%08x' % struct.unpack('<I', struct.pack('<f', hs))[0]),
               *((n, 'u32', v) for n, v in (('per', own), ('rows', rows), ('kv_layer', 0), ('topk', TOPK), ('from_ctl', 1), ('commit', 0), ('qh', 16), ('hd', 256),
                                            ('ih', ih), ('idim', idim), ('d', 0), ('stride', CAPACITY), ('first', 0), ('group', rows), ('span', span), ('window', 0)))]
    return [(scan, [2 * SMS, 1, 1], [256, 1, 1], keys + per * row),
            ('k_dsa_select_step', [rows, 1, 1], [512, 1, 1], (8192 + TOPK + 2 * 16 + 4 + 256) * 4)], scalars


class Checkout:
    """The files of one commit, from the objects of the verifier's own clone: its working tree is not read."""

    def __init__(self, folder, want, what):
        self.folder, self.commit = Path(folder), want['commit']
        need(self.git('rev-parse', self.commit + '^{tree}').decode().strip() == want['tree'], f'the {what} checkout has another tree')
        self.time = int(self.git('show', '-s', '--format=%ct', self.commit))
        self.blobs = {}
        for line in self.git('ls-tree', '-rz', self.commit).split(b'\0')[:-1]:
            meta, _, path = line.partition(b'\t')
            mode, kind, h = meta.decode().split()
            if kind == 'blob' and mode != '120000':
                self.blobs[path.decode()] = h
        self.read = functools.lru_cache(None)(lambda path: self.git('cat-file', 'blob', self.blobs[path]))

    def git(self, *a):
        env = {'PATH': os.environ.get('PATH', os.defpath), 'LC_ALL': 'C', 'GIT_CONFIG_NOSYSTEM': '1', 'GIT_CONFIG_GLOBAL': os.devnull,
               'GIT_NO_REPLACE_OBJECTS': '1', 'GIT_NO_LAZY_FETCH': '1'}
        r = subprocess.run(['git', '-C', self.folder, *a], capture_output=True, env=env)
        need(r.returncode == 0, f'git {a[0]} failed in {self.folder}: {r.stderr.decode(errors="replace").strip()}')
        return r.stdout

    def sha(self, path, what):
        need(path in self.blobs, f'{what}: {path} is not in commit {self.commit}')
        return hashed(self.read(path))


class Packet:
    def __init__(self, folder):
        self.folder, self.receipts = folder, set()

    def open(self, h, what):
        f = self.folder / sha(h, what)
        need(f.is_file() and not f.is_symlink(), f'{what}: no artifact {h}')
        b = f.read_bytes()
        need(hashed(b) == h, f'{what}: artifact {h} has other bytes')
        return b

    def receipt(self, h, what):
        b = self.open(h, what)
        need(h not in self.receipts, f'{what} is another receipt of this packet too')
        self.receipts.add(h)
        return b

    def json(self, p, key, fields):
        v = obj(load(self.receipt(p['provenance'][key]['sha256'], key), key), 'schema ' + fields, key)
        need(v['schema'] == 'k11-pair/1', f'{key}: schema {v["schema"]!r}')
        return v


def calls(p, packet, runs, scores_only=False):
    """Every call, its launches and each byte it read or wrote. What the packet shows of the outputs before the run.

    With `scores_only` the selections may not be outputs. Their buffers are inputs, as they were before the run."""
    need(len(p['cases']) == len(CALLS) and len(p['launches']) == 2 * len(CALLS), f'{len(p["cases"])} calls and {len(p["launches"])} launches, not 24 and 48')
    streams, roles = {s['name']: s for s in p['inputs'] + p['outputs']}, {}
    outputs, saved, kept, slots, starts = {s['name'] for s in p['outputs']}, {'scores': 0, 'sel': 0}, 0, 0, set()
    for c, (idim, ih, own) in enumerate(CALLS):
        rows, at = len(POSITIONS) * own, f'call {c}'
        case, want = p['cases'][c], expected(c)
        need(same(case['scalars'], {'idx_dim': idim, 'idx_heads': ih, 'entry_rows': own, 'rows': rows, 'sm_count': SMS}), f'{at}: scalars {case["scalars"]}')
        # An output can name the saved buffer that it started from. A pointer to either is a pointer to the output.
        before = {streams[n]['alias']['stream']: n for n in case['streams'] if n in outputs and streams[n]['alias']}
        both, scalars = dispatch(c)
        for l, (kernel, grid, block, shared) in zip(p['launches'][2 * c:], both):
            what = f'{at}, {kernel}'
            need(same([l['case'], l['kernel'], l['grid'], l['block'], l['shared_bytes']], [c, kernel, grid, block, shared]),
                 f'{what}: launched as {l["kernel"]} {l["grid"]} {l["block"]} with {l["shared_bytes"]} shared bytes in call {l["case"]}')
            need([a['name'] for a in l['args']] == POINTERS + [n for n, _, _ in scalars], f'{what}: the arguments are not the fields of DsaP in order')
            for a in l['args'][:len(POINTERS)]:
                n = a['name']
                if n not in want:
                    need(same(a, {'name': n, 'type': 'u64', 'value': 0}), f'{what}: {n} is not null')
                    continue
                need('stream' in a and a['offset'] == (EDGE if n in ('scores', 'sel') else 0), f'{what}: {n} does not point to its first element')
                name = before.get(a['stream'], a['stream'])
                need(roles.setdefault((c, n), name) == name, f'{what}: {n} is another buffer than in the scan')
            for a, (n, t, v) in zip(l['args'][len(POINTERS):], scalars):
                need(same(a, {'name': n, 'type': t, 'value': v}), f'{what}: {n} is {a.get("value")!r}, not {v!r}')
        own_streams = {n: s for (i, n), s in roles.items() if i == c}
        rest = set(case['streams']) - set(own_streams.values()) - set(before)
        need(len(case['streams']) == 7 + len(before) and len(set(own_streams.values())) == 6 and len(rest) == 1, f'{at}: its streams are not its six buffers and the keys')
        own_streams['keys'] = rest.pop()
        kinds = {'q_idx': ('bf16', [rows, ih, idim], [ih * idim * 2, idim * 2, 2]), 'head_w': ('f32', [rows, ih], [ih * 4, 4]),
                 'scores': ('f32', [rows, CAPACITY], [CAPACITY * 4, 4]), 'sel': ('i32', [rows, TOPK], [TOPK * 4, 4])}
        for n, name in own_streams.items():
            s, output = streams[name], n == 'scores' or n == 'sel' and not scores_only
            need((name in outputs) == output and (output or s['alias'] is None), f'{at}: {name} is no buffer of its own for {n}')
            if n in kinds:
                need(same([s['dtype'], s['shape'], s['strides']], list(kinds[n])), f'{at}: {name} is laid out as {s["dtype"]} {s["shape"]} {s["strides"]}')
            need(n == 'sel' or n not in kinds or s['nonfinite'] == 'bits', f'{at}: {name} is not compared bit for bit')
            fill = (UNSET if n == 'scores' else SEL_FILL) if output else b''
            guard = fill * (EDGE // len(fill)) if output else b''
            if output:
                need(s['guard'] == [EDGE, EDGE] and s['prefill'] == fill.hex() and s['offset'] == EDGE, f'{at}: {name} has not the guards and fill of the contract')
            if s['alias']:
                first = streams[s['alias']['stream']]
                need(s['alias']['offset'] == 0 and first['bytes'] == s['bytes'] and first['name'] not in outputs, f'{at}: {first["name"]} is not the whole of {name} before the run')
                b = (packet.folder / first['sha256']).read_bytes()
                body = b[EDGE:-EDGE]
                need(b[:EDGE] == guard == b[-EDGE:], f'{at}: {first["name"]}: a guard has not its fill before the run')
                need(body == (UNSET * (len(body) // 4) if n == 'scores' else body[:1] * len(body)), f'{at}: {first["name"]}: its elements do not start as one fill')
                saved[n] += 1
                if n == 'sel':
                    starts.add(body[:1].hex())
                    slots += len(body) // 4
                    kept += sum(want[n][i:i + 4] == body[i:i + 4] for i in range(0, len(body), 4))
            if n == 'sel' and scores_only:
                b = (packet.folder / s['sha256']).read_bytes()
                need(b == SEL_FILL * (len(want[n]) + 2 * EDGE), f'{at}: {name} is not the buffer of the selections before the run')
                continue
            full = guard + want[n] + guard
            got = [(f'{k} capture', packet.folder / 'runs' / h / name) for k, h in runs.items()] if output else [('input', packet.folder / s['sha256'])]
            for side, f in got:
                b = f.read_bytes()
                if b != full:
                    i = next((i for i, (x, y) in enumerate(zip(b, full)) if x != y), min(len(b), len(full)))
                    raise Wrong(f'{at}: {name}, {side}: byte {i} is not what the sources give for {n}')
    fill = {n: 'saved' if i == len(CALLS) else f'unverified: declared, and saved for {i} of {len(CALLS)} calls' for n, i in saved.items()}
    if scores_only:
        need(saved['scores'] == len(CALLS), f'only {saved["scores"]} of {len(CALLS)} calls have their scores before the run')
        return {'scores': fill['scores'], 'sel': 'not checked: the packet has these buffers only before the run'}
    if kept and saved['sel'] == len(CALLS):
        fill['sel'] = f'unverified: saved, but {kept} of {slots} selected positions have their right value before the run'
    return {**fill, 'selection fill in the saved bytes': sorted(starts),
            'selected positions that equal their saved initial bytes, so that a missing write is not seen': kept if saved['sel'] else None}


def first_difference(good, bad, w, what):
    need(len(bad) == len(good) and bad != good, f'{what}: its record is not the changed buffer')
    i = next(i for i, (x, y) in enumerate(zip(good, bad)) if x != y)
    need([i, '%02x' % good[i], '%02x' % bad[i]] == [w['index'], w['expected'], w['mutated']], f'{what}: its record first differs at byte {i}, not as predicted')


def controls(p, packet, pair, run, programs, now):
    """The faults that were put in. Each record is what the changed run read or wrote, so it can be compared again. Which kinds changed an output."""
    good = {s['name']: packet.folder / s['sha256'] for s in p['inputs']} | {s['name']: packet.folder / 'runs' / run / s['name'] for s in p['outputs']}
    kinds, before = set(), {s['alias']['stream'] for s in p['outputs'] if s['alias']}
    before |= {a['stream'] for l in p['launches'] for a in l['args'] if a['name'] == 'sel'} - {s['name'] for s in p['outputs']}
    for f in p['falsifiers']:
        at, w = f'falsifier {f["name"]}', f['observed']
        need(when(f['observed_utc'], at) <= now, f'{at} is from the future')
        b = packet.receipt(f['record_sha256'], at)
        need(w['where'] not in before, f'{at}: {w["where"]} is an output before the run, not an input')
        need(f['kind'] != 'compiled_mutant' or f['breaks'] == 'outputs', f'{at}: a compiled mutant that breaks {f["breaks"]}, not outputs')
        kinds.add((f['kind'], f['breaks']))
        if f['breaks'] == 'dispatch':
            v = load(b, at)
            need(isinstance(v, list) and len(v) == len(p['launches']), f'{at}: its record is not the list of launches')
            changed = [i for i, (x, y) in enumerate(zip(p['launches'], v)) if not same(x, y)]
            need(changed and changed[0] == w['index'], f'{at}: its record does not first differ at launch {w["index"]}')
        else:
            first_difference(good[w['where']].read_bytes(), b, w, at)
    # Stricter than proof_manifest.py: here an altered input that changes an output does not replace the compiled mutant.
    for want in (('altered_input', 'inputs'), ('compiled_mutant', 'outputs')):
        need(want in kinds, f'no {want[0]} that breaks {want[1]}')

    v = packet.json(p, CONTROLS, 'mutant_sha256 guard wrong_commit')
    need(v['mutant_sha256'] == programs[MUTANT], 'the controls are of another mutant')

    def failed(c, what):
        need(type(c['exit']) is int and c['exit'] != 0 and same(c['control_exit'], 0), f'{what}: the changed one must fail and the unchanged one pass')
        return packet.receipt(c['record_sha256'], what)
    g = obj(v['guard'], 'where index expected mutated exit control_exit record_sha256', 'guard control')
    s = next((s for s in p['outputs'] if s['name'] == g['where']), None)
    need(s and type(g['index']) is int and (0 <= g['index'] < EDGE or s['bytes'] - EDGE <= g['index'] < s['bytes']), 'guard control: not in a guard')
    first_difference(good[g['where']].read_bytes(), failed(g, 'guard control'), g, 'guard control')
    sides = []
    for c in pm.some(v['wrong_commit'], 'wrong_commit'):
        side = obj(c, 'side exit control_exit record_sha256', 'wrong commit control')['side']
        need(side in ('consumer', 'emulator'), f'wrong commit control: side {side!r}')
        what = f'wrong {side} control'
        t = obj(load(failed(c, what), what), 'emulator consumer', what)
        other = 'consumer' if side == 'emulator' else 'emulator'
        need(same(t[other], pair[other]) and isinstance(t[side], dict) and set(t[side]) == set(pair[side]), f'{what}: it changes more than the {side}')
        need(sha(t[side]['commit'], what, pm.GIT) != pair[side]['commit'], f'{what}: it has the right commit')
        sides.append(side)
    need(sorted(sides) == ['consumer', 'emulator'], f'wrong commit controls of {sides}')
    return sorted(kind for kind, breaks in kinds if breaks == 'outputs')


def closure(p, packet, repos, programs):
    """Which files each program was compiled from. Those of the two commits are compared with the commits."""
    v = packet.json(p, CLOSURE, 'roots workdir files programs')
    roots = obj(v['roots'], 'consumer emulator', 'closure roots')
    for what, d in (*roots.items(), ('workdir', v['workdir'])):
        need(isinstance(d, str) and d.startswith('/') and d != '/' and posixpath.normpath(d) == d, f'closure: {what} is no absolute folder')
    a, b = (r + '/' for r in roots.values())
    need(not a.startswith(b) and not b.startswith(a), 'closure: one checkout is inside the other')
    need(isinstance(v['files'], dict) and v['files'], 'closure: no files')
    obj(v['programs'], ' '.join(programs), 'closure programs')

    names = {}  # of the pinned files that a private copy could stand in for
    for side, parts in (('consumer', [CUDA + d for d in ('kernels/', 'shim/', 'include/')] + [WRAPPER]), ('emulator', ['emu/', 'adapters/sparkplug/'])):
        for path in repos[side].blobs:
            if path.startswith(tuple(parts)):
                names.setdefault(path.rsplit('/', 1)[-1], []).append((side, path))
    emulator_names = {n for n, l in names.items() if any(side == 'emulator' for side, _ in l)}

    def place(path):
        for side, root in roots.items():
            if path.startswith(root + '/'):
                return side, path[len(root) + 1:]
        return 'system' if path.startswith(('/usr/include/', '/usr/lib/', '/usr/local/include/')) else 'private', path

    private = {}
    for path, h in v['files'].items():
        side, rel = place(path)
        sha(h, f'closure: {path}')
        if side in repos:
            need(repos[side].sha(rel, 'closure') == h, f'closure: {path} has not the bytes of the {side} commit')
            need(side != 'consumer' or not rel.startswith(OLD_EMULATOR) or rel.rsplit('/', 1)[-1] not in emulator_names, f'closure: {rel} is of the emulator that the pin replaces')
        elif side == 'private':
            private[path] = packet.open(h, f'closure: {path}')

    used, read, objects = set(), {}, {}
    for role in programs:
        c = obj(v['programs'][role], 'sha256 units', f'closure of {role}')
        need(c['sha256'] == programs[role], f'closure of {role}: it is of another program')
        read[role], objects[role], sources = {}, set(), []
        for u in pm.some(c['units'], f'closure of {role}: units'):
            obj(u, 'source object_sha256 depfile_sha256', f'closure of {role}: a unit')
            what = f'{role}, {u["source"]}'
            packet.open(u['object_sha256'], f'{what}: object')
            need(u['object_sha256'] not in objects[role], f'{what}: this object is there twice')
            objects[role].add(u['object_sha256'])
            try:
                _, tokens = de.parse_depfile(packet.open(u['depfile_sha256'], f'{what}: depfile'), repeats=True)
            except de.Wrong as w:
                raise Wrong(f'{what}: {w}') from None
            files = [posixpath.normpath(posixpath.join(v['workdir'], t)) for t in tokens]
            need(files[0] == u['source'], f'{what}: the depfile is of {files[0]}')
            for f in files:
                need(f in v['files'], f'{what}: {f} was read and is not in the closure')
            need(u['source'] not in read[role], f'{what}: compiled twice')
            sources.append(u['source'])
            read[role][u['source']] = {place(f) for f in files}
            used.update(files)
    need(used == set(v['files']), f'closure: no unit read {sorted(set(v["files"]) - used)[:3]}')

    need(not objects[REFERENCE] & (objects[pm.CPU] | objects[MUTANT]), 'the reference shares an object with the emulator run')
    of = {role: set().union(*units.values()) for role, units in read.items()}
    for path in private:
        b, name = private[path], path.rsplit('/', 1)[-1]
        changed = name in names and all(b != repos[side].read(rel) for side, rel in names[name])
        need(not changed or name not in emulator_names and all(('private', path) not in of[r] for r in (REFERENCE, pm.CPU)), f'closure: {path} stands in for a pinned file')
    need(not any(side == 'emulator' or rel.endswith('/k11_dsa.cu') for side, rel in of[REFERENCE]), 'the reference is compiled with the emulator or the kernel')
    need(p['reference']['sha256'] in [v['files'][f] for f in v['files'] if place(f) in of[REFERENCE]], 'the named reference is not in its program')
    need(('consumer', KERNEL) in of[pm.CPU], 'the emulator run is compiled without the pinned kernel')
    for role in (pm.CPU, MUTANT):
        for unit in UNITS:
            need(roots['emulator'] + '/' + unit in read[role], f'{role} is linked without the pinned {unit}')
        need(any(('emulator', CORE) in unit and any(rel.endswith('/k11_dsa.cu') for _, rel in unit) for unit in read[role].values()),
             f'{role}: no kernel compiled with the pinned emulator')
    extra = of[MUTANT] - of[pm.CPU]
    need(extra and all(side == 'private' for side, _ in extra), 'the mutant is not compiled from a changed private file')
    need(any(private[path] not in (repos['consumer'].read(KERNEL), *(private[f] for s, f in of[pm.CPU] if s == 'private')) for _, path in extra), 'the mutant changes no byte')
    return sorted(private)


def build(p, packet, repos, runs, records, now):
    """The files under the build keys of the provenance."""
    for k, x in p['provenance'].items():
        need(x['class'] in pm.OPEN if k in LIVE else x['class'] == pm.CLOSED, f'{k}: {x["class"]} is not for a CPU packet')
    v = packet.json(p, CLEAN, 'before after producers')
    times = []
    for k in ('before', 'after'):
        c = obj(v[k], 'utc consumer emulator', f'{k} the build')
        times.append(when(c['utc'], f'{k} the build'))
        for side, repo in repos.items():
            want = {'commit': repo.commit, 'tree': repo.git('rev-parse', repo.commit + '^{tree}').decode().strip(), 'changed': []}
            need(same(c[side], want), f'{k} the build: the {side} checkout was not the clean pinned commit')
    programs = obj(v['producers'], ' '.join(PROGRAMS), 'producers')
    need(len(set(programs.values())) == len(programs), 'two of the programs are the same')
    for role in programs:
        need(packet.open(programs[role], f'program {role}')[:4] == b'\x7fELF', f'program {role} is no ELF file')
        need(role == MUTANT or records[role]['producer_sha256'] == programs[role], f'{role} ran another program than the one built')
    need(times[0] >= datetime.datetime.fromtimestamp(max(r.time for r in repos.values()), datetime.timezone.utc), 'the build is older than the commits')
    for role, r in records.items():
        need(times[0] <= when(r['started_utc'], role) and when(r['finished_utc'], role) <= times[1] <= now, f'the {role} run is not between the two looks at the checkouts')

    v = packet.json(p, SELECTOR, 'selector launcher wrapper files')
    need([v['selector'], v['launcher'], v['wrapper']] == [ID, 'spk_k_dsa_index', 'k11_emu_index'], 'another selector, launcher or wrapper')
    need(same(v['files'], {f: repos['consumer'].sha(f, SELECTOR) for f in PINNED}), 'the selected files are not those of the consumer commit')

    v = packet.json(p, TOOLCHAIN, 'compiler version arch flags environment')
    for k in ('compiler', 'version'):
        pm.words(v[k], k)
    need(v['arch'] in ('aarch64', 'x86_64'), f'arch {v["arch"]!r}')
    flags = pm.some(v['flags'], 'flags')
    need(all(isinstance(f, str) for f in flags), 'a flag is no text')
    need(not any(UNSAFE.fullmatch(f) for f in flags), 'compiled with flags that change the arithmetic')
    for want, kind in FLAGS.items():
        last = next((f for f in reversed(flags) if re.fullmatch(kind, f)), None)
        need(last == want, f'compiled with {last}, not {want}')
    need(isinstance(v['environment'], dict) and not SEARCH & set(v['environment']), 'the environment changes what is included or loaded')

    v = packet.json(p, ELF, 'programs loaded cubin')
    need(same(v['programs'], programs), 'the ELF receipt is of other programs')
    need(v['cubin'] is None, 'a CPU packet has no cubin')
    need(isinstance(v['loaded'], dict) and v['loaded'], 'no loaded libraries')
    for f, h in v['loaded'].items():
        need(f.startswith('/'), f'loaded library {f!r} has no absolute path')
        sha(h, f)
    return programs


def check(m, ledger, artifacts, consumer, emulator, author, pair, now=None, scores_only=False):
    """What the packet shows and what it does not. Raises Wrong."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    need(isinstance(m, dict), 'the manifest is no object')
    for side in ('consumer', 'emulator'):
        need(same(m.get(side), pair[side]), f'stale or other {side}: the pair is {pair[side]["commit"]}')
    need(hashed(ledger) == pair['ledger_sha256'], 'another ledger')
    target = {'emulator': pair['emulator'], 'consumer': pair['consumer'], 'ledger_sha256': pair['ledger_sha256'], 'claims': {ID: {'axis': 'kernel', 'author': author, 'selector': ID}}}
    pm.check(m, ledger, artifacts, target=target)
    need(same({k: m['roster'][k] for k in ('count', 'sha256')}, pair['roster']), 'another roster')
    x = next((x for x in m['entries'] if x['id'] == ID), None)
    need(x and x['state'] == 'cpu_match', f'{ID} is no cpu_match')
    need(all(y is x or y['state'] == 'planned' for y in m['entries']), 'the packet speaks for more than this test')
    need(x['labels'][pm.CPU_ROUTE]['state'] == 'not_run', 'the ordinary CPU route needs its own review')

    repos = {side: Checkout(d, pair[side], side) for side, d in (('consumer', consumer), ('emulator', emulator))}
    pin = re.findall(rb'const COMMIT: &str = "([0-9a-f]{40})";', repos['consumer'].read(PIN) if PIN in repos['consumer'].blobs else b'')
    need(pin == [pair['emulator']['commit'].encode()], 'the consumer commit pins another emulator')

    p, packet = x['proof'], Packet(artifacts)
    case = packet.open(p['case_sha256'], 'case')
    need(f'fn {TEST}()'.encode() in case and b'scan_scores::check(' in case, 'the case is not this test')
    need([p['source']['path']] + [k['path'] for k in p['kernels']] == [SOURCE, KERNEL], 'other source or kernels')
    for f in (p['source'], *p['kernels'], *p['headers']):
        side = 'consumer' if f['path'] in repos['consumer'].blobs else 'emulator'
        need(repos[side].sha(f['path'], 'source') == f['sha256'], f'{f["path"]} has not the bytes of the pair')
    runs = {REFERENCE: p['reference_run_sha256'], pm.CPU: x['labels'][pm.CPU]['receipt_sha256']}
    records = {k: load(packet.receipt(h, k), k) for k, h in runs.items()}

    initial = calls(p, packet, runs, scores_only)
    programs = build(p, packet, repos, runs, records, now)
    private = closure(p, packet, repos, programs)
    changed = controls(p, packet, pair, runs[pm.CPU], programs, now)
    return {'result': 'cpu_match of this packet only', 'certified': 0, 'id': ID, 'consumer': pair['consumer']['commit'], 'emulator': pair['emulator']['commit'],
            'scope': 'scores only' if scores_only else 'scores and selections', 'manifest_sha256': None, 'calls': len(CALLS), 'launches': 2 * len(CALLS),
            'scores_sha256': hashed(b''.join(expected(c)['scores'] for c in range(len(CALLS)))),
            'selection_sha256': None if scores_only else hashed(b''.join(expected(c)['sel'] for c in range(len(CALLS)))),
            'outputs_before_the_run': initial,
            'controls_that_change_an_output': changed,
            'missing': [*MISSING, 'signed independent decision', *['the selections of all calls'] * scores_only],
            'to_read': {'private files of the build, which no commit has': private,
                        'recorded and not checked': ['system headers', 'loaded libraries', 'compiler and flags', 'link', 'that the programs were run']}}


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    a.add_argument('manifest', type=Path)
    for n in ('ledger', 'artifacts', 'consumer', 'emulator'):
        a.add_argument('--' + n, type=Path, required=True)
    a.add_argument('--author', required=True, help='who was assigned the proof, from the assignment and not from the packet')
    a.add_argument('--scores-only', action='store_true', help='the scores are the only outputs of the packet; the selections stay unchecked')
    a = a.parse_args(argv)
    try:
        b = a.manifest.read_bytes()
        r = check(load(b, 'the manifest'), a.ledger.read_bytes(), a.artifacts, a.consumer, a.emulator, a.author, PAIR, scores_only=a.scores_only)
    except (Wrong, OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError) as w:
        print(f'refused: {w if isinstance(w, Wrong) else repr(w)}')
        return 1
    print(json.dumps(r | {'manifest_sha256': hashed(b)}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
