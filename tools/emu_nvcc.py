#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Builds unchanged CUDA sources for the emulator, with the command line of nvcc. docs/EMU_NVCC.md says what holds.

    emu_nvcc.py -O2 -std=c++17 -c kernels.cu -o kernels.o
    emu_nvcc.py kernels.o main.cpp -o program

It runs g++ and the passes of tools/ for launches, inline PTX and `extern __shared__` memory. A .cu file is CUDA, and other sources go to g++ as they are. Set CUDA_EMULATOR_LIBRARY to
libcuda_emulator_sim.a if it is not beside the headers in build/ or lib/, CUDA_EMULATOR_CCCL to the include/cccl of a CUDA toolkit for CUB, Thrust and libcu++,
and CUDA_EMULATOR_NVTX to a folder with nvtx3/ if there is none beside them."""
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import launch_syntax  # noqa: E402
import ptx_module  # noqa: E402

FLAGS = ['-U_FORTIFY_SOURCE', '-fno-strict-aliasing', '-fno-extern-tls-init', '-ffp-contract=off', '-pthread', '-DCUDA_EMU_ENABLE_TEXTURES', '-DCUDA_EMU_ENABLE_HALF_CLASSES']
SOURCES, OBJECTS = {'.cu': 'cu', '.c': 'c', '.cc': 'c++', '.cpp': 'c++', '.cxx': 'c++', '.C': 'c++'}, {'.o', '.a', '.so', '.obj', '.lib'}
MAGIC = b'\x50\xed\x55\xba\x01\x00\x10\x00'  # nvcc's container of device code
OURS = {'cuda', 'cudart', 'cudart_static', 'cudadevrt'}  # libraries that the emulator is

LIBRARY = set('''algorithm any array atomic barrier bit bitset cassert cctype cerrno cfenv cfloat charconv chrono cinttypes climits clocale cmath codecvt compare complex concepts condition_variable
    coroutine csetjmp csignal cstdarg cstddef cstdint cstdio cstdlib cstring ctime cuchar cwchar cwctype deque exception execution expected filesystem format forward_list fstream functional future
    initializer_list iomanip ios iosfwd iostream istream iterator latch limits list locale map memory memory_resource mutex new numbers numeric optional ostream queue random ranges ratio regex
    scoped_allocator semaphore set shared_mutex source_location span spanstream sstream stack stacktrace stdexcept stdfloat stop_token streambuf string string_view strstream syncstream system_error
    thread tuple type_traits typeindex typeinfo unordered_map unordered_set utility valarray variant vector version'''.split())
C_LIBRARY = set('assert complex ctype errno fenv float inttypes limits locale math setjmp signal stdarg stdbool stddef stdint stdio stdlib string tgmath time uchar wchar wctype'.split())

# Options with a value: long names and short ones, as nvcc lists them
VALUE = {'output-file': 'o', 'pre-include': 'include', 'library': 'l', 'define-macro': 'D', 'undefine-macro': 'U', 'include-path': 'I', 'system-include': 'isystem', 'library-path': 'L',
         'output-directory': 'odir', 'std': 'std', 'x': 'x', 'optimize': 'O', 'compiler-options': 'Xcompiler', 'linker-options': 'Xlinker', 'dependency-output': 'MF', 'dependency-target-name': 'MT',
         'machine': 'm', 'stdlib': 'stdlib', 'ftemplate-depth': 'ftemplate-depth', 'ftemplate-backtrace-limit': 'ftemplate-backtrace-limit', 'fmax-errors': 'fmax-errors', 'default-stream': 'default-stream',
         'ftz': 'ftz', 'prec-div': 'prec-div', 'prec-sqrt': 'prec-sqrt', 'fmad': 'fmad', 'relocatable-device-code': 'rdc', 'gpu-architecture': 'arch', 'gpu-code': 'code', 'generate-code': 'gencode',
         'compiler-bindir': 'ccbin', 'cudart': 'cudart', 'cudadevrt': 'cudadevrt', 'maxrregcount': 'maxrregcount', 'threads': 't', 'Werror': 'Werror', 'ptxas-options': 'Xptxas', 'nvlink-options': 'Xnvlink',
         'archive-options': 'Xarchive', 'nvprune-options': 'Xnvprune', 'libdevice-directory': 'ldir', 'target-directory': 'target-dir', 'keep-dir': 'keep-dir', 'split-compile': 'split-compile',
         'split-compile-extended': 'split-compile-extended', 'optimization-info': 'opt-info', 'Ofast-compile': 'Ofc', 'dopt': 'dopt', 'diag-error': 'diag-error', 'diag-suppress': 'diag-suppress',
         'diag-warn': 'diag-warn', 'static-global-template-stub': 'static-global-template-stub', 'device-entity-has-hidden-visibility': 'device-entity-has-hidden-visibility', 'entries': 'e',
         'brief-diagnostics': 'brief-diag', 'jump-table-density': 'jtd', 'time': 'time', 'tile-preview': 'tile-preview', 'archiver-binary': 'arbin', 'host-linker-script': 'hls', 'apply-controls': 'apply-controls'}
SWITCH = {'compile': 'c', 'preprocess': 'E', 'generate-dependencies': 'M', 'generate-nonsystem-dependencies': 'MM', 'generate-dependencies-with-compile': 'MD',
          'generate-nonsystem-dependencies-with-compile': 'MMD', 'generate-dependency-targets': 'MP', 'device-c': 'dc', 'shared': 'shared', 'debug': 'g', 'device-debug': 'G', 'profile': 'pg',
          'disable-warnings': 'w', 'no-exceptions': 'noeh', 'use_fast_math': 'use_fast_math', 'dryrun': 'dryrun', 'verbose': 'v', 'device-link': 'dlink', 'cuda': 'cuda', 'ptx': 'ptx', 'cubin': 'cubin',
          'fatbin': 'fatbin', 'optix-ir': 'optix-ir', 'ltoir': 'ltoir', 'device-w': 'dw', 'lib': 'lib', 'run': 'run', 'relocatable-link': 'r', 'version': 'version'}
# These change nothing here: the device is one GB10, the code is the host's, and a program is linked as a whole
NOTHING = {'enable-tile', 'tile-only', 'simt-only', 'link', 'objdir-as-tempdir', 'objtemp', 'allow-unsupported-compiler', 'generate-line-info', 'lineinfo', 'dlink-time-opt', 'dlto', 'lto', 'gen-opt-lto',
           'no-host-device-initializer-list', 'nohdinitlist', 'no-host-device-move-forward', 'nohdmoveforward', 'expt-relaxed-constexpr', 'extended-lambda', 'expt-extended-lambda', 'm64', 'use-local-env',
           'forward-unknown-to-host-compiler', 'forward-unknown-to-host-linker', 'forward-unknown-opts', 'dont-use-profile', 'noprof', 'keep', 'save-temps', 'extra-device-vectorization', 'prune',
           'keep-device-functions', 'source-in-ptx', 'src-in-ptx', 'restrict', 'Wreorder', 'Wdefault-stream-launch', 'Wmissing-launch-bounds', 'Wext-lambda-captures-this', 'Wno-deprecated-declarations',
           'Wno-deprecated-gpu-targets', 'Wconversion', 'resource-usage', 'res-usage', 'extensible-whole-program', 'ewp', 'no-compress', 'display-error-number', 'err-no', 'no-display-error-number',
           'no-err-no', 'no-device-link', 'nodlink', 'fdevice-syntax-only', 'augment-host-linker-script', 'aug-hls', 'no-align-double'}
QUIET = {'arch', 'code', 'gencode', 'ccbin', 'cudart', 'cudadevrt', 'maxrregcount', 't', 'Xptxas', 'Xnvlink', 'Xarchive', 'Xnvprune', 'ldir', 'target-dir', 'keep-dir', 'split-compile', 'split-compile-extended',
         'opt-info', 'Ofc', 'dopt', 'diag-error', 'diag-suppress', 'diag-warn', 'static-global-template-stub', 'device-entity-has-hidden-visibility', 'e', 'brief-diag', 'jtd', 'time', 'tile-preview', 'arbin',
         'hls', 'rdc', 'Werror', 'm'}
WITHOUT = 'device code needs the nvcc of a toolkit, and CUDA_EMULATOR_NVCC names none'
REFUSED = {'use_fast_math': 'its other sequences of operations are not there', 'ptx': WITHOUT, 'cubin': WITHOUT, 'fatbin': WITHOUT, 'optix-ir': 'there is no device code',
           'ltoir': 'there is no device code', 'dw': 'it is for whole programs of device code', 'lib': 'use ar', 'run': 'run the program yourself', 'cuda': 'there is no C++ with stubs', 'r': 'not there', 'dryrun': 'each step reads what the one before it wrote. -v shows the commands and runs them'}
LISTS = {'include', 'l', 'D', 'U', 'I', 'isystem', 'L', 'Xcompiler', 'Xlinker'}  # nvcc splits these at commas


class Refuse(ValueError):
    pass


def tokens(arguments):
    """The arguments, with those of @files and --options-file"""
    out, it = [], iter(arguments)
    for a in it:
        if a.startswith('@'):
            out += tokens(shlex.split(pathlib.Path(a[1:]).read_text()))
        elif a in ('--options-file', '-optf') or a.startswith(('--options-file=', '-optf=')):
            out += tokens(shlex.split(pathlib.Path(a.split('=', 1)[1] if '=' in a else next(it)).read_text()))
        else:
            out.append(a)
    return out


def split(value):
    """At commas, but not those behind a backslash or in quotes, as in -DLIST=1\\,2"""
    return [re.sub(r'\\(.)', r'\1', x) if '\\' in x else x for x in re.findall(r'(?:\\.|"[^"]*"|[^,\\])+', value)]


def parse(arguments):
    """The options by their short names, in their order, and the files"""
    shorts, options, files = {v: v for v in VALUE.values()}, [], []
    names = {**VALUE, **shorts}
    switches = {**SWITCH, **{v: v for v in SWITCH.values()}, **{'use-fast-math': 'use_fast_math'}}
    # -lname, -O2, -DX and their like stand together. The longest name counts
    glued = sorted(('o', 'l', 'D', 'U', 'I', 'isystem', 'L', 'O', 't', 'm', 'MF', 'MT', 'include'), key=len, reverse=True)
    it = iter(tokens(arguments))
    language = None
    for a in it:
        if a == '-' or not a.startswith('-'):
            files.append((a, language))
            continue
        body = a.lstrip('-')
        name, eq, value = body.partition('=')
        if eq and name in names:
            key = names[name]
        elif body in switches:
            options.append((switches[body], None))
            continue
        elif body in NOTHING or (eq and name in NOTHING):
            if not re.fullmatch(r'link|.*lto|dlink-time-opt|.*temps?|keep|objtemp|prune|expt-.*prune.*', name):  # an object of nvcc has to have PTX
                options.append(('for nvcc', a))
            continue
        elif body in names:
            key = names[body]
            value = next(it, None)
            if value is None:
                raise Refuse(f'{a} needs a value')
        else:
            key = next((g for g in glued if body.startswith(g)), None)
            if a.startswith('--') or key is None:
                if body.startswith(('W', 'f')) and not a.startswith('--'):  # to the host's compiler, as with -forward-unknown-to-host-compiler
                    if body.startswith('Wl,'):
                        options.append(('Xlinker', body[3:]))
                    else:
                        options.append(('host', a))
                    continue
                raise Refuse(f'{a}: an option that is not known here')
            value = body[len(key):].removeprefix('=')
        if key == 'x':
            if value not in ('cu', 'c++', 'c'):
                raise Refuse(f'-x {value}: a language that is not known here')
            language = value
            continue
        for v in split(value) if key in LISTS else [value]:
            options.append((key, v))
    return options, files


LABEL = 'cuda_emu_asm_of_the_host'


def unmarked(text, cccl=None):
    """Takes the preprocessor's lines with file and number out of the asm statements, where the pass for PTX wants none, and leaves the others, by which the compiler names a place. The names
    that headers of the system give to functions with asm are no PTX and get their word back"""
    out, system, headers = [], False, set()
    for line in text.splitlines(True):
        if m := re.match(r'# \d+ "((?:[^"\\]|\\.)*)"((?: \d)*)', line):
            headers |= {m[1]} if {'1', '3'} <= set(m[2]) and not (cccl and m[1].startswith(str(cccl))) else set()
            system = m[1] in headers  # a line about a macro does not say whose its file is, neither one of ours there nor NULL here
        elif system and 'cuda_emu_ptx_asm' in line:
            line = re.sub(r'\bcuda_emu_ptx_asm\b', LABEL, line)
        out.append(line)
    text, out, end = ''.join(out), [], 0
    for m in re.finditer(r'\bcuda_emu_ptx_asm\b', text):
        if m.start() < end:
            continue
        depth, at = 0, m.end()
        for t in launch_syntax.TOKEN.finditer(text, m.end()):
            depth += (t[0] == '(') - (t[0] == ')')
            at = t.end()
            if t[0] in (')', ';') and depth == 0:
                break
        out += [text[end:m.start()], re.sub(r'^#[^\n]*\n', '', text[m.start():at], flags=re.M)]
        end = at
    return ''.join([*out, text[end:]])


def sections(data):
    """The sections of an object for 64 bits: (name, bytes)"""
    if data[:5] != b'\x7fELF\x02':
        return
    number = lambda at, size: int.from_bytes(data[at:at + size], 'little')
    table, size, count, names = number(40, 8), number(58, 2), number(60, 2), number(62, 2)
    count, names = count or number(table + 32, 8), number(table + 40, 4) if names == 0xFFFF else names  # more than 65,279 sections
    place = lambda i: (number(table + i * size + 24, 8), number(table + i * size + 32, 8))
    text = place(names)[0]
    for i in range(count):
        at = text + number(table + i * size, 4)
        if number(table + i * size + 4, 4) != 8:  # .bss has no bytes
            start, length = place(i)
            yield data[at:data.index(b'\0', at)].decode(errors='replace'), data[start:start + length]


def ptx_in(data):
    """The PTX in nvcc's containers of device code"""
    out, at = [], data.find(MAGIC)
    while at >= 0:
        end = at + int.from_bytes(data[at + 6:at + 8], 'little')
        stop = end + int.from_bytes(data[at + 8:at + 16], 'little')
        while end < stop:
            head, size = int.from_bytes(data[end + 4:end + 8], 'little'), int.from_bytes(data[end + 8:end + 16], 'little')
            text = data[end + head:end + head + size].split(b'\0')[0]
            if data[end:end + 2] == b'\1\0' and b'.version' in text[:4000]:
                out.append(text)
            end += head + size
        at = data.find(MAGIC, stop)
    return out


class Build:
    def __init__(self, arguments):
        self.options, self.files = parse(arguments)
        self.has = {k: v for k, v in self.options}
        self.root = HERE.parent
        self.headers = next((p for p in (self.root / 'emu', self.root / 'include/cuda_emulator', self.root) if (p / 'nvcc.h').exists()), None)
        if not self.headers:
            raise Refuse('the headers of the emulator are not beside this tool')
        self.cxx = os.environ.get('CXX', 'g++')
        cccl = os.environ.get('CUDA_EMULATOR_CCCL')
        self.cccl = pathlib.Path(cccl) if cccl else None
        nvcc = os.environ.get('CUDA_EMULATOR_NVCC')
        # NVTX has only headers, and they work as they are. A toolkit has them beside CCCL
        beside = [os.environ.get('CUDA_EMULATOR_NVTX'), self.cccl and self.cccl.resolve().parent, nvcc and pathlib.Path(nvcc).resolve().parent.parent / 'include']
        nvtx = next((p for p in beside if p and (pathlib.Path(p) / 'nvtx3').is_dir()), None)
        self.toolkit = pathlib.Path(nvcc).resolve().parent.parent if nvcc else None  # for device code, and for NVRTC
        self.tool = nvcc
        self.nvcc = nvcc if any(k in ('ptx', 'cubin', 'fatbin') for k, _ in self.options) else None
        self.through = os.environ.get('CUDA_EMULATOR_DEVICE_CODE') == 'nvcc'  # nvcc compiles all, and the emulator runs the PTX
        if self.through and not nvcc:
            raise Refuse('CUDA_EMULATOR_DEVICE_CODE=nvcc needs CUDA_EMULATOR_NVCC, the nvcc of a toolkit')
        for k, v in self.options if not self.nvcc and not self.through else []:
            if k in REFUSED:
                raise Refuse(f'-{k}: {REFUSED[k]}')
            if (k, v) in (('ftz', 'true'), ('prec-div', 'false'), ('prec-sqrt', 'false')):
                raise Refuse(f'-{k}={v}: it changes the numbers of a kernel, and the emulator has those of the default')
        self.compile, self.told = [], False
        for k, v in self.options:
            if k in ('D', 'U', 'I'):
                self.compile.append(f'-{k}{v}')
            elif k in ('isystem', 'include'):
                self.compile += [f'-{k}', v]
            elif k in ('std', 'stdlib', 'ftemplate-depth', 'ftemplate-backtrace-limit', 'fmax-errors'):
                self.compile.append(f'-{k}={v}')
            elif k == 'Xcompiler' or k == 'host':
                self.compile += shlex.split(v)
            elif k in ('g', 'pg', 'w', 'shared'):
                self.compile += [] if k == 'shared' else [f'-{k}']
            elif k == 'O':
                self.compile.append(f'-O{v}')
            elif k == 'G':
                self.compile.append('-g')
            elif k == 'noeh':
                self.compile.append('-fno-exceptions')
            elif k == 'default-stream' and v == 'per-thread':
                self.compile.append('-DCUDA_API_PER_THREAD_DEFAULT_STREAM=1')
        if not any(k == 'std' for k, _ in self.options):
            self.compile.insert(0, '-std=c++17')
        rtc = [f'-DCUDA_EMU_NVRTC="{self.toolkit / "include/nvrtc.h"}"'] if self.toolkit else []
        self.common = [*FLAGS, *rtc, f'-I{self.headers / "include/nvcc"}', f'-I{self.headers}', f'-I{self.headers / "include"}'] + (['-isystem', str(self.cccl)] if self.cccl else []) + (['-idirafter', str(nvtx)] if nvtx else [])

    def run(self, *command, **more):
        command = [str(c) for c in command]
        if 'v' in self.has:
            print('#$', shlex.join(command), file=sys.stderr)
        done = subprocess.run(command, **more)
        if done.returncode:
            raise subprocess.CalledProcessError(done.returncode, command, done.stdout, done.stderr)
        return done

    def language(self, file, language):
        kind = language or SOURCES.get(pathlib.Path(file).suffix)
        if not kind and (pathlib.Path(file).suffix in OBJECTS or re.search(r'\.so\.[\d.]+$', file)):
            return 'object'
        if not kind:
            raise Refuse(f'{file}: a kind of file that is not known here')
        return kind

    def order(self, source, work, base):
        """The headers in front of a CUDA source. The functions of <math.h> have a GB10's bits by device_math.h and device_math64.h (host_math.h leaves host code the host's), which stand behind the headers of the C++ library and of
        CCCL. So those that the project names come first, with the macros of its files that are for CCCL"""
        first = ['-include', 'nvcc.h', '-include', 'launch_syntax.h']
        cccl = ['-include', 'cccl.h'] if self.cccl else []
        found = self.run(self.cxx, *base, *first, *cccl, '-DCUDA_EMULATOR_TRANSLATE_PTX', '-x', 'c++', '-M', '-MG', source, stdout=subprocess.PIPE, text=True).stdout
        files = [pathlib.Path(re.sub(r'\\(.)', r'\1', f)) for f in re.findall(r'(?:\\.|\S)+', found.replace('\\\n', ' '))[1:]]
        theirs, home = {f for f in files if self.cccl and self.cccl in f.parents}, self.headers.resolve()
        there, lines = {str(f.relative_to(self.cccl)) for f in theirs} | {f.name for f in files if f.name in LIBRARY or f.suffix == '.h' and f.name[:-2] in C_LIBRARY}, []
        for f in files:
            if f in theirs or not f.is_file() or home in f.resolve().parents or str(f).startswith('/usr/'):
                continue
            text = f.read_text(errors='replace')
            if theirs:
                lines += [m[0] for m in re.finditer(r'^[ \t]*#[ \t]*define[ \t]+(?:THRUST|CUB|_?CCCL|_?LIBCUDACXX)_\w+(?:[^\n\\]|\\\n|\\.)*', text, re.M)]
            lines += [f'#include <{m[1]}>' for m in re.finditer(r'^[ \t]*#[ \t]*include[ \t]*[<"]([^>"\n]+)[>"]', text, re.M) if m[1] in there]
        head = work / 'first.h'
        place = {line: i for i, line in reversed([*enumerate(lines)])}
        ordered = sorted(place, key=lambda x: (2 if 'define' not in x and '/' in x else 1 if 'define' in x else 0, place[x]))  # the C++ library, macros, CCCL
        head.write_text('\n'.join(['#pragma once', *ordered, '#include "device_math.h"', '#include "host_math.h"', *([] if theirs else ['#include "ptx_traps.h"']), '']))
        return [*first, *(cccl if theirs else []), '-include', str(head)]

    def object(self, source, kind, to, work):
        base = [*self.compile, *self.common]
        deps = []
        for k, v in self.options:
            if k in ('MD', 'MMD', 'MP'):
                deps.append(f'-{k}')
            elif k in ('MF', 'MT'):
                deps += [f'-{k}', v]
        if deps and 'MF' not in self.has:
            deps += ['-MF', str(pathlib.Path(to).with_suffix('.d'))]
        if deps and 'MT' not in self.has:
            deps += ['-MT', str(to)]
        if self.through:
            self.run(self.tool, '-gencode', 'arch=compute_121a,code=compute_121a', '-no-compress', *self.given(), *deps, *(['-x', kind] if kind != SOURCES.get(pathlib.Path(source).suffix) else []),
                     '-c', source, '-o', to)
            return
        if kind != 'cu':
            self.run(self.cxx, *(x for x in base if x != '-ffp-contract=off'), *deps, *(['-x', kind] if kind != SOURCES.get(pathlib.Path(source).suffix) else []), '-c', source, '-o', to)
            return
        if self.has.get('fmad') != 'false' and 'w' not in self.has and not self.told:
            self.told = True
            print('emu_nvcc: note: the kernels are built as with -fmad=false, so a product and a sum of theirs round twice. With this option on both sides a GB10 gives the same bits', file=sys.stderr)
        first = self.order(source, work, base)
        plain, low, asm, last = (work / x for x in ('in.ii', 'launches.ii', 'asm.ii', 'out.ii'))
        self.run(self.cxx, *base, *deps, *first, '-DCUDA_EMULATOR_TRANSLATE_PTX', '-x', 'c++', '-E', source, '-o', plain)
        text = plain.read_text(errors='surrogateescape')
        text, _ = launch_syntax.lower(text)
        low.write_text(unmarked(text, self.cccl), errors='surrogateescape')
        if 'cuda_emu_ptx_translation_required' in text:
            self.run(sys.executable, '-IB', HERE / 'inline_ptx.py', low, '-o', asm, stdout=subprocess.DEVNULL)
            low = asm
        last.write_text(low.read_text(errors='surrogateescape').replace(LABEL, '__asm__'), errors='surrogateescape')
        self.run(self.cxx, *(x for x in self.compile if not re.match(r'-[DUI]', x)), *FLAGS, '-Wno-unknown-pragmas', '-Wno-attributes', '-fpreprocessed', '-c', last, '-o', to)

    def given(self):
        """The options that nvcc gets as they are: all but those that say for which device it compiles, what comes out, and what is linked"""
        given = []
        for k, v in self.options:
            if k in ('ptx', 'cubin', 'fatbin', 'o', 'arch', 'gencode', 'code', 'Xptxas', 'Xnvlink', 'c', 'l', 'L', 'v', 'odir', 'Xlinker', 'shared', 'MF', 'MT', 'MD', 'MMD', 'MP'):
                continue
            given += ['-rdc=true'] if k == 'dc' else [f'-{k}'] if v is None else [f'-{k}', v] if k in ('isystem', 'include', 'Xcompiler') else [f'-{k}{v}'] if k in ('D', 'U', 'I', 'O') else [v] if k in ('host', 'for nvcc') else [f'-{k}={v}']
        return given

    def device(self):
        """A module for the driver's functions: PTX for an sm_121a from the nvcc of a toolkit, also in place of a cubin or a fatbin. All options for numbers go to it"""
        names = [v for k, v in self.options if k == 'o']
        sources = [f for f, _ in self.files]
        if len(sources) != 1:
            raise Refuse('one source for each module')
        kind = next(k for k, _ in self.options if k in ('ptx', 'cubin', 'fatbin'))
        to = names[-1] if names else str(pathlib.Path(self.has.get('odir', '.')) / f'{pathlib.Path(sources[0]).stem}.{kind}')
        self.run(self.nvcc, '-ptx', '-arch=sm_121a', *self.given(), sources[0], '-o', to)

    def library(self):
        given = os.environ.get('CUDA_EMULATOR_LIBRARY')
        places = [pathlib.Path(given)] if given else [self.root / d / 'libcuda_emulator_sim.a' for d in ('build', 'lib', 'lib64')]
        found = next((p for p in places if p.is_file()), None)
        if not found:
            raise Refuse('libcuda_emulator_sim.a is not there: build it, or set CUDA_EMULATOR_LIBRARY')
        return found

    def main(self):
        if 'version' in self.has:
            print('emu_nvcc: the options of nvcc 13.5 for the emulator of an sm_121a')
            return
        if not self.files:
            raise Refuse('no input files')
        if self.nvcc:
            return self.device()
        kinds = [(f, self.language(f, k if pathlib.Path(f).suffix not in OBJECTS else None)) for f, k in self.files]
        sources = [(f, k) for f, k in kinds if k != 'object']
        out = self.has.get('o')
        with tempfile.TemporaryDirectory(prefix='emu-nvcc-') as folder:
            work = pathlib.Path(folder)
            if 'E' in self.has or 'M' in self.has or 'MM' in self.has:
                for f, k in sources:
                    base = [*self.compile, *self.common]
                    how = '-E' if 'E' in self.has else '-MM' if 'MM' in self.has else '-M'
                    self.run(self.cxx, *base, *(self.order(f, work, base) if k == 'cu' else []), '-x', 'c++' if k == 'cu' else k, how, f, *(['-o', out] if out else []))
                return
            if 'dlink' in self.has:  # the device code of a program is linked with the host's, so this object is empty
                (work / 'empty.cpp').write_text('')
                self.run(self.cxx, '-c', work / 'empty.cpp', '-o', out or 'a_dlink.o')
                return
            only = 'c' in self.has or 'dc' in self.has
            if only and out and len(sources) > 1:
                raise Refuse('-o with -c and more than one source')
            objects = []
            for i, (f, k) in enumerate(kinds):
                if k == 'object':
                    objects.append(f)
                    continue
                each = work / str(i)
                each.mkdir()
                to = (out or pathlib.Path(self.has.get('odir', '.')) / (pathlib.Path(f).stem + '.o')) if only else each / (pathlib.Path(f).stem + '.o')
                self.object(f, k, to, each)
                objects.append(str(to))
            if only:
                return
            link = []
            for k, v in self.options:
                if k == 'L':
                    link.append(f'-L{v}')
                elif k == 'l' and v not in OURS:
                    link += [*([f'-L{self.toolkit / "lib64"}'] if self.toolkit and v.startswith('nvrtc') else []), f'-l{v}']
                elif k == 'Xlinker':
                    link += ['-Xlinker', v]
                elif k in ('g', 'pg', 'shared'):
                    link.append(f'-{k}')
                elif k in ('Xcompiler', 'host'):
                    link += shlex.split(v)
            places = [pathlib.Path(v) for k, v in self.options if k == 'L']
            archives = [next((p / f'lib{v}.a' for p in places if (p / f'lib{v}.a').is_file()), None) for k, v in self.options if k == 'l' and v not in OURS]
            ours = [*objects, *(str(a) for a in archives if a)]
            named = self.shared(ours, work)
            objects += self.translated(ours, work)
            self.run(self.cxx, '-pthread', *objects, *link, *named, *self.modules(ours, work), '-ldl', '-lm', '-latomic', '-o', out or 'a.out')

    def translated(self, objects, work):
        """C++ of the PTX that objects of nvcc have, each text once. The sources of -rdc=true have their PTX in another section, and all of it becomes one text"""
        texts, apart, ids = {}, [], []
        for o in self.plain(objects, work / 'device'):
            data = pathlib.Path(o).read_bytes()
            for name, text in sections(data):
                if name == '.nv_fatbin':
                    texts.update({x: None for x in ptx_in(text)})
                elif name == '__nv_relfatbin':
                    apart += ptx_in(text)[:1]
                    ids += re.findall(r'\b__cudaRegisterLinkedBinary_\w+', self.run('nm', '-u', o, stdout=subprocess.PIPE, text=True).stdout)
        if len(apart) != len(ids):
            raise Refuse('an object of -rdc=true without PTX: compile it with this tool, or with -gencode arch=compute_121a,code=compute_121a -no-compress')
        if apart:
            whole = ptx_module.join([x.decode(errors='surrogateescape') for x in apart])
            texts[whole.encode(errors='surrogateescape')] = None
            source = work / 'linked.cpp'
            source.write_text('extern "C" {\nvoid cuda_emu_linked_binary(void (*)(void**), const char*);\nstatic const char text[] = ' + '\n'.join(json.dumps(x + '\n') for x in whole.split('\n')[:-1]) + ';\n' +
                              '\n'.join(f'void {x}(void (*registers)(void**), void*, void*, void (*)(void*)) {{ cuda_emu_linked_binary(registers, text); }}' for x in ids) + '\n}\n')
            self.run(self.cxx, '-c', source, '-o', work / 'linked.o')
        texts = {x: work / f'device{i}' for i, x in enumerate(texts)}

        def one(item):
            text, place = item
            place.with_suffix('.ptx').write_bytes(text)
            self.run(sys.executable, '-IB', HERE / 'ptx_module.py', place.with_suffix('.ptx'), '-o', place.with_suffix('.cpp'))
            self.run(self.cxx, '-std=c++17', '-O1', '-w', *FLAGS, f'-I{self.headers}', f'-I{self.headers / "include"}', '-c', place.with_suffix('.cpp'), '-o', place.with_suffix('.o'))
            return str(place.with_suffix('.o'))
        with ThreadPoolExecutor(os.cpu_count()) as pool:
            return [*pool.map(one, texts.items()), *([str(work / 'linked.o')] if apart else [])]

    def modules(self, objects, work):
        """The library of the emulator. A program that loads PTX gets all of it, for the C++ that tools/ptx_module.py makes while the program runs, and the command for that"""
        library = self.library()
        found = self.run('nm', '-u', *objects, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout
        if not re.search(r'\bcu(ModuleLoad|LinkAdd|LibraryLoad)', found):
            return [library]
        tool = work / 'ptx_tool.cpp'
        command = f'{shlex.quote(sys.executable)} -IB {shlex.quote(str(HERE / "ptx_module.py"))}'
        tool.write_text(f'extern "C" {{ extern const char cuda_emu_ptx_tool[]; const char cuda_emu_ptx_tool[] = {json.dumps(command)}; }}\n')
        return ['-rdynamic', '-x', 'c++', tool, '-x', 'none', '-Wl,--whole-archive', library, '-Wl,--no-whole-archive']

    def plain(self, objects, work):
        """The objects themselves, and those of archives"""
        plain = [o for o in objects if pathlib.Path(o).suffix in ('.o', '.obj')]
        for i, a in enumerate(o for o in objects if pathlib.Path(o).suffix in ('.a', '.lib')):
            place = work / f'archive{i}'
            place.mkdir(parents=True)
            self.run('ar', 'x', pathlib.Path(a).resolve(), cwd=place)
            plain += [str(p) for p in place.iterdir()]
        return plain

    def shared(self, objects, work):
        plain = self.plain(objects, work / 'names')
        return self.run(sys.executable, '-IB', HERE / 'shared_memory.py', *plain, stdout=subprocess.PIPE, text=True).stdout.split() if plain else []


def main():
    try:
        Build(sys.argv[1:]).main()
    except (Refuse, launch_syntax.Refuse, ptx_module.Refuse, OSError) as error:
        sys.exit(f'emu_nvcc: {error}')
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode if error.returncode > 0 else 1)


if __name__ == '__main__':
    main()
