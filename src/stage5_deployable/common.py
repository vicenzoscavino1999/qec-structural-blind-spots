"""Shared pilot settings. The parent project and the hardware cache are read-only."""
import os,hashlib,json
from pathlib import Path
import tempfile
import numpy as np
SEED=20261202
OUT=Path(os.environ.get("QEC_REPLAY_WORK", Path(tempfile.gettempdir())/"qec-public-transfer")).resolve()
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(path,obj):
    tmp=path.with_suffix('.part');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8');tmp.replace(path)
def seed(key):
    return int.from_bytes(hashlib.blake2s((str(SEED)+'/'+key).encode(),digest_size=4).digest(),'little')
def pack_obs(bits):
    return bits.astype(np.int64) @ (1<<np.arange(bits.shape[1],dtype=np.int64))
def mat(key):
    from scipy.sparse import csc_matrix
    a=np.load(OUT/(key+'.npz'))
    h=csc_matrix((np.ones(len(a['rows']),dtype=np.uint8),a['rows'],a['ptr']),shape=(int(a['nd']),len(a['p'])))
    return a,h,a['L'],a['p']
def arrays(key):
    a,h,l,p=mat(key)
    return a,h,l,p,np.unpackbits(a['U'],axis=1,count=h.shape[0],bitorder='little')
