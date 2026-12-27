from pathlib import Path
import hashlib,sys
def get(path,pin):
    blob=(Path(sys.argv[1])/path).read_bytes()
    assert hashlib.sha256(blob).hexdigest()==pin
    return blob
input_data=get('input.bin','806962c8d59242e2ae271b128e9d746912e01cc6ae35cd22e69743ab3ec680cd')
got=get('ascending.bin','4ea6199169f558dceea0a659cfb27a484455416e45c9af69c098082b3c45434b')
qkv=input_data[-333*1728:][:333*1600]
pages=[1,3,2,0,8,5]
def read(start,width):
    def row(i):
        rec=pages[i//256]*256+i%256
        at=start+64+rec*width
        return got[at:at+width]
    return b''.join(row(i) for i in range(304))
heads=got[45002080+64+300*8:45002080+64+304*8]
Path('above.bin').write_bytes(qkv[300*1600:302*1600]+heads+read(44135392,20)+read(43361120,336))
