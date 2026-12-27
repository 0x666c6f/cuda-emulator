from pathlib import Path
import hashlib,sys
def get(path,pin):
    blob=(Path(sys.argv[1])/path).read_bytes()
    assert hashlib.sha256(blob).hexdigest()==pin
    return blob
input_data=get('input.bin','806962c8d59242e2ae271b128e9d746912e01cc6ae35cd22e69743ab3ec680cd')
got=get('ascending.bin','4ea6199169f558dceea0a659cfb27a484455416e45c9af69c098082b3c45434b')
qkv=input_data[-333*1728:][:333*1600]
pool=got[43361120+64:44135392-64]
assert len(pool)==9*256*336
pages=[1,3,2,0,8,5]
def row(i):
    at=(pages[i//256]*256+i%256)*336
    return pool[at:at+336]
Path('short.bin').write_bytes(qkv[255*1600:258*1600]+b''.join(row(i) for i in range(258)))
