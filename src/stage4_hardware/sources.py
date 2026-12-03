"""Selective, integrity-checked acquisition for the two Block 4 hardware records."""
import concurrent.futures as cf
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import tempfile
import urllib.request as url
import zipfile
import zlib

CACHE=Path(os.environ.get('QEC_HW_CACHE',Path(tempfile.gettempdir())/'qec_b4_hardware_v1')).resolve()
WILLOW='https://zenodo.org/api/records/13273331/files/google_105Q_surface_code_d3_d5_d7.zip/content'
ZIP_SIZE=5716907033
TAG='09cc674091116ee898f8c8bbb2c9c57817e36f1c'
GITHUB='https://raw.githubusercontent.com/ZhideLu/Exp_BivariateBicycleCode/'+TAG+'/'
RL='decoding_results/correlated_matching_decoder_with_rl_optimized_prior/'
CENTROS={3:'q4_5',5:'q4_7',7:'q6_7'}
# Each row is (family, code or distance, basis, rounds, released shots, selected shots).
CELLS={f'w{d}{b}{t}':('willow',d,b,t,50000,50000) for d,t in ((3,10),(5,10),(7,1)) for b in 'ZX'}
CELLS['w7Z10']=('willow',7,'Z',10,50000,2000)
CELLS.update({f'k{k}{b}1':('kunlun',k,b,1,n,n) for k,b,n in [(4,'Z',63758),(4,'X',62429),(6,'Z',77397),(6,'X',84525)]})
CELLS['k4Z2']=('kunlun',4,'Z',2,47148,10000)
PILOT={'w3Z10':(256,'5f88925465c824c14d3097d11a2b9608b56e8f59fad778589068dd8dfa581dfe'),
       'w5Z10':(64,'9bdcb95b8d43d0b90ca70f03cd6ad3444a5e73ea396cdad80ca92d8dcad3f091'),
       'k4Z1':(128,'0d747aacc2ec221f8ecb82f69e5c3d29574a3d6f85e1a16c4e294bd3d2c9d9a6')}
def sha(data):
    return hashlib.sha256(data).hexdigest()
def filehash(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_bytes(data);tmp.replace(path)
def save(path,obj):
    atomic(path,(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1)+'\n').encode('utf8'))
def indices(key):
    import numpy as np
    n,m=CELLS[key][-2:]
    return np.arange(n,dtype=np.int64) if n==m else np.random.default_rng(42026).choice(n,m,replace=False)
def piloto(key):
    import numpy as np
    if key not in PILOT:return []
    size,digest=PILOT[key]
    ids=np.random.default_rng(42026).choice(CELLS[key][-2],size,replace=False).tolist()
    assert sha(json.dumps(ids,separators=(',',':')).encode())==digest
    return ids
def request(address,limit,r=None):
    hdr={'User-Agent':'QEC-Block4-research/1','Accept-Encoding':'identity'}
    if r:
        hdr['Range']=f'bytes={r[0]}-{r[1]}'
        address+=f'?b4range={r[0]}-{r[1]}'
    for attempt in range(3):
        try:
            with url.urlopen(url.Request(address,headers=hdr),timeout=20) as f:
                if r and (f.status!=206 or f.headers.get('Content-Range')!=f'bytes {r[0]}-{r[1]}/{ZIP_SIZE}'):
                    raise OSError('El servidor no entregó el rango ZIP solicitado')
                data=f.read(limit+1)
                if len(data)>limit or (r and len(data)!=limit):raise OSError('Longitud inválida')
                return data
        except OSError:
            if attempt==2:raise
def wrange(lo,hi):
    if hi-lo>16000000:raise ValueError('Rango ZIP excesivo')
    return request(WILLOW,hi-lo+1,(lo,hi))
class RemoteZip(io.RawIOBase):
    def __init__(self):
        self.pos=0;self.tail=wrange(ZIP_SIZE-100000,ZIP_SIZE-1)
    def seekable(self):return True
    def seek(self,o,w=0):
        self.pos=(0,self.pos,ZIP_SIZE)[w]+o;return self.pos
    def tell(self):return self.pos
    def read(self,n=-1):
        lo=self.pos;hi=ZIP_SIZE if n<0 else min(ZIP_SIZE,lo+n);self.pos=hi
        if hi<=lo:return b''
        if lo>=ZIP_SIZE-len(self.tail):return self.tail[lo-ZIP_SIZE+len(self.tail):hi-ZIP_SIZE+len(self.tail)]
        return wrange(lo,hi-1)
def archivos(key):
    fam,k,b,t,_,_=CELLS[key]
    if fam=='willow':
        prefix=f'google_105Q_surface_code_d3_d5_d7/d{k}_at_{CENTROS[k]}/{b}/r{t:02d}/'
        return [prefix+n for n in ['detection_events.b8','obs_flips_actual.b8','metadata.json','circuit_ideal.stim',RL+'obs_flips_predicted.b8',RL+'error_model.dem']]
    code='18_4_4' if k==4 else '18_6_3'
    return [code+'/Set_decoder_para_'+code+'.pkl',code+f'/Experimental_results/Logical_{b}_num_cycles_{t}.mat',
            code+f'/Experimental_data/remove_leakage_ldpc_test_result_logical_{b}_cycle_num={t}']
def local(name):return CACHE/'datos'/name
def inspect_indices():
    wp=CACHE/'willow_indice.json';gp=CACHE/'kunlun_indice.json'
    if not wp.exists():
        with zipfile.ZipFile(RemoteZip()) as z:
            save(wp,{i.filename:[i.file_size,i.compress_size,i.header_offset,i.CRC] for i in z.infolist()})
    if not gp.exists():
        tree=json.loads(request('https://api.github.com/repos/ZhideLu/Exp_BivariateBicycleCode/git/trees/'+TAG+'?recursive=1',4000000))
        assert tree['sha']==TAG and not tree['truncated']
        save(gp,{x['path']:[x['size'],x['sha']] for x in tree['tree'] if x['type']=='blob'})
    return json.loads(wp.read_bytes()),json.loads(gp.read_bytes())
def preparar():
    wi,gi=inspect_indices()
    def one(name):
        path=local(name);was=path.is_file()
        if name in wi:
            n,c,o,crc=wi[name]
            if was:data=path.read_bytes()
            else:
                rec=wrange(o,o+c+400);head=struct.unpack_from('<I5H3I2H',rec)
                assert head[0]==0x04034b50 and rec[30:30+head[-2]].decode()==name
                offset=30+head[-2]+head[-1];payload=rec[offset:offset+c]
                data=zlib.decompress(payload,-15) if head[3]==8 else payload
            assert len(data)==n and zlib.crc32(data)==crc,name
            meta={'crc32':f'{crc:08x}','comprimido_B':c}
        else:
            n,blob=gi[name]
            data=path.read_bytes() if was else request(GITHUB+name,n)
            assert len(data)==n and hashlib.sha1(f'blob {n}\0'.encode()+data).hexdigest()==blob,name
            meta={'git_blob_sha1':blob}
        if not was:atomic(path,data)
        return name,dict(bytes=n,sha256=sha(data),**meta)
    names=sorted({f for key in CELLS for f in archivos(key)})
    with cf.ThreadPoolExecutor(5) as ex:manifest=dict(ex.map(one,names))
    save(CACHE/'fuentes.json',manifest)
    return manifest
if __name__=='__main__':
    print(len(preparar()),'archivos verificados', flush=True)
