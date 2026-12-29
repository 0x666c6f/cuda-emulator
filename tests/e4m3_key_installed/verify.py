"""Check the packed tensor-key conversion against exact FP16 and GB10 bits."""
from hashlib import sha256
from pathlib import Path
from struct import iter_unpack
from subprocess import check_output
import sys


def widen(code):
    magnitude = code & 0x7f
    if magnitude == 0x7f:
        return 0x7fff
    sign = (code & 0x80) << 8
    if magnitude < 8:
        if not magnitude:
            return sign
        leading = magnitude.bit_length() - 1
        return sign | ((leading + 6) << 10) | ((magnitude << (10 - leading)) & 0x3ff)
    exponent, fraction = divmod(magnitude, 8)
    return sign | ((exponent + 8) << 10) | (fraction << 7)


def main(executable):
    capture = Path(__file__).with_name('e4m3-gb10.bin').read_bytes()
    if sha256(capture).hexdigest() != 'bc2a4bb7c0a27718211ee725ecf57a50ef2c1c998dd93f94bdbbbc65e32daafe':
        raise ValueError('bad retained GB10 capture')
    nominal = check_output([executable])
    control = check_output([executable, '--preserve-nan-sign'])
    if len(capture) != 4 * 65536 or len(nominal) != len(capture) or len(control) != len(capture):
        raise ValueError('wrong result count')
    if nominal != capture or control == capture:
        raise ValueError('nominal comparison or wrong-result control failed')
    mismatches = nan_lanes = changed_lanes = 0
    for pair, ((want,), (wrong,)) in enumerate(zip(iter_unpack('<I', capture), iter_unpack('<I', control))):
        lo, hi = pair & 255, pair >> 8
        if want != (widen(lo) | widen(hi) << 16):
            raise ValueError(f'independent expectation differs for pair {pair:04x}')
        fault_mask = (0x8000 if lo == 0xff else 0) | (0x80000000 if hi == 0xff else 0)
        if wrong ^ want != fault_mask:
            raise ValueError(f'wrong control result for pair {pair:04x}')
        mismatches += wrong != want
        nan_lanes += ((lo & 127) == 127) + ((hi & 127) == 127)
        changed_lanes += (lo == 255) + (hi == 255)
    if (mismatches, nan_lanes, changed_lanes) != (511, 1024, 512):
        raise ValueError('unexpected coverage or control count')
    print('65536 packed GB10 words matched, including 1024 NaN lanes')
    print('Wrong NaN sign rejected in 511 packed words, affecting 512 lanes')


if __name__ == '__main__':
    main(sys.argv[1])
