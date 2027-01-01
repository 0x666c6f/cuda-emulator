# SPDX-License-Identifier: Apache-2.0
"""Indirect calls of PTX modules against a GB10 (gpuq gate 2675, two equal runs). README.md says what each part holds.

check.py calls|faults|host CXX LIBRARY"""
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GB10 = dict(line.split(': ', 1) for line in (HERE / 'gb10.txt').read_text().splitlines())
UNREACHABLE = 'call through fp: not a function of the module that the call may reach (a GB10 ends the kernel with error 700, CUDA_ERROR_ILLEGAL_ADDRESS)'
UNDEFINED = 'call through proto: f64 has other sizes of results or parameters than the .callprototype, which PTX leaves undefined'
# What the emulator does: the words of the GB10 where PTX defines them, a stop by name where the GB10 ends the kernel with 700, and a stop where PTX leaves it undefined
WANT = {'case0': GB10['case0'], 'case3': GB10['case3'], 'case7': GB10['case7'], 'case6': UNDEFINED, 'case8': UNREACHABLE, 'case9': UNREACHABLE}
FAULTS = {  # changes of tools/ptx_module.py, and the cases whose outcome must change
    'targets not looked at': ('                allowed = lists[label]\n', "                allowed = [x for x, g in self.m.functions.items() if g.defined]\n", {'case8'}),
    'sizes not compared': ('                if sizes is not None and mine != sizes:\n', '                if False:\n', {'case6'}),
    'unreachable values let through to the first function': ("            cases.append(f'::emu::stop(\"call through {callee}: not a function",
                                                          "            cases.append(f'{name_of(allowed[0])}({result}, given); break;')\n            cases.append(f'::emu::stop(\"call through {callee}: not a function", {'case8', 'case9'}),
}


def env(tools):
    out = {k: v for k, v in os.environ.items() if k != 'CUDA_EMULATOR_PTX'}
    out.update(CXX=sys.argv[2], CUDA_EMULATOR_LIBRARY=str(Path(sys.argv[3]).resolve()), CUDA_EMULATOR_PTX=f'{sys.executable} -IB {tools / "ptx_module.py"}')
    return out


def program(work):
    out = work / 'load'
    done = subprocess.run([sys.executable, '-IB', ROOT / 'tools/emu_nvcc.py', '-std=c++17', '-O1', HERE / 'load.cpp', '-lcuda', '-o', out], env=env(ROOT / 'tools'), timeout=900)
    assert done.returncode == 0
    return out


def outcome(load, case, tools):
    done = subprocess.run([load, HERE / f'{case}.ptx'], env=env(tools), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=900)
    if done.returncode == 0:
        return done.stdout.strip().split(': ', 1)[1]
    m = re.search(r'cuda_emu: (.*) \(block', done.stderr)
    assert done.returncode < 0 and m, (case, done.returncode, done.stderr[-400:])
    return m[1]


def calls(work):
    load = program(work)
    got = {case: outcome(load, case, ROOT / 'tools') for case in WANT}
    assert got == WANT, {c: (WANT[c], got[c]) for c in WANT if got[c] != WANT[c]}
    print(f'{len(WANT)} calls: 3 as on the GB10, 2 that the GB10 ends with 700 stop by name, 1 that PTX leaves undefined stops by name')


def faults(work):
    load = program(work)
    for i, (what, (old, new, cases)) in enumerate(FAULTS.items()):
        tools = work / f'root{i}' / 'tools'  # the tool finds the headers beside its folder
        shutil.copytree(ROOT / 'tools', tools)
        (tools.parent / 'emu').symlink_to(ROOT / 'emu')
        text = (tools / 'ptx_module.py').read_text()
        assert text.count(old) == 1, what
        (tools / 'ptx_module.py').write_text(text.replace(old, new))
        changed = {case for case in WANT if outcome(load, case, tools) != WANT[case]}
        assert changed == cases, (what, changed)
        print(f'{what}: seen in {", ".join(sorted(changed))} and no other case')


def host(work):
    """The C++ of an indirect call never takes the register for an address of the host: it compares it with the functions that the call may reach"""
    for case in ('case3', 'case6', 'case7', 'case8', 'case9'):
        out = work / f'{case}.cpp'
        subprocess.run([sys.executable, '-IB', ROOT / 'tools/ptx_module.py', HERE / f'{case}.ptx', '--strict', '-o', out], check=True, timeout=300)
        text = out.read_text()
        assert 'reinterpret_cast<::emu::ptx_module::Function>' not in text and 'p_fp == ::uint64_t(::uintptr_t(&p_f' in text, case
    print('5 modules with indirect calls: the callee is compared with functions of the module, never called through the register')


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    with tempfile.TemporaryDirectory(prefix='ptx-module-calls-') as folder:
        {'calls': calls, 'faults': faults, 'host': host}[sys.argv[1]](Path(folder))
