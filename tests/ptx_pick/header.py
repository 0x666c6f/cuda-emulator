# SPDX-License-Identifier: Apache-2.0
"""Optional local replay of unchanged assembly strings from CUDA 13.5."""
from pathlib import Path
import hashlib
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generate


def prepare(include, work):
    header = include / 'crt/device_functions.hpp'
    data = header.read_bytes()
    signature = hashlib.sha256(data).hexdigest()
    if signature != '777ecfa553964b3b8bca046a840ddaec0326030f99c1b1a573f797938dc9dd29':
        raise SystemExit('Expected CUDA 13.5 crt/device_functions.hpp from the measured build')
    generate.generate(work)
    # Select the actual device path of each function, without shipping the header.
    parts = re.findall(r'__DEVICE_HOST_FUNCTIONS_STATIC_DECL__ ((?:unsigned )?int (__vi\w+)\([^;{}]+\)\s*\{.*?\n\})',
                       data.decode(), re.S)
    if len(parts) != 36 or {name for _, name in parts} != {name for name, *_ in generate.functions()}:
        raise SystemExit('Unexpected __vi function list')
    src = '\n'.join('__device__ ' + text.replace(name, 'from_header' + name) for text, name in parts)
    p = subprocess.run(['c++', '-E', '-P', '-x', 'c++', '-D__CUDA_AND_AT_LEAST_SM_90__', '-D__CUDA_ARCH__=1210',
                        '-'], input=src, text=True, capture_output=True, timeout=30, check=True)
    if len(re.findall(r'\basm\s*\(', p.stdout)) != 36:
        raise SystemExit('Expected one inline assembly block per device definition')
    entry = (HERE / 'pick.cu').read_text()
    slot = '__global__ void choose('
    (work / 'header.cu').write_text(entry.replace(slot, p.stdout + '\n' + slot))
    path = work / 'choices.inc'
    path.write_text(path.read_text().replace('__vi', 'from_header__vi'))
    print(signature, '36 device function bodies selected')


if __name__ == '__main__':
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
