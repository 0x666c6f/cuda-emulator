"""Extract the E4M3 expansion column from the authenticated #197 capture."""
from pathlib import Path
import runpy
import struct
import sys

probe = runpy.run_path(sys.argv[1])
n, inputs = probe['packet']()
probe['verify'](inputs, probe['INPUT'])
capture = probe['load'](8 * (2 * n + probe['HALVES'] + probe['PACKED']))
start = n + probe['HALVES']
expected = b''.join(struct.pack('<I', probe['PAIR'].unpack_from(capture, 8 * (start + i))[0])
                    for i in range(probe['PACKED']))
Path(sys.argv[2]).write_bytes(expected)
